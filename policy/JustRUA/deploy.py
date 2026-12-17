"""RoboDojo entry point. The native Cartesian planner lives in the environment."""
import os
import threading
import time
from contextlib import ExitStack
from dataclasses import replace

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import deploy as eef
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect import deploy as runner
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.docs import eef_docs_from_joint_docs

from .policy import JustRUAPolicy


class _GuideOnlyObserver:
    """Lightweight placeholder exposing Observer.guide while DepthPro loads."""

    def __init__(self, guide: str):
        self.guide = guide


def _parallel_startup_enabled() -> bool:
    raw = os.environ.get("JUSTRUA_PARALLEL_STARTUP", "1")
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}


def eval_one_episode(TASK_ENV, model_client):
    if os.environ.get("EVAL_ENV_TYPE") == "debug":
        # Exercise the actual server/decode/action transport without a model account or physics.
        from XPolicyLab.policy.demo_policy.deploy import eval_one_episode as debug_episode
        return debug_episode(TASK_ENV, model_client)

    from .actor import CodingClient
    from .observations import Observer

    with ExitStack() as resources:
        def make_policy(*, action_spec, env, task_env):
            t0 = time.monotonic()
            timings: dict[str, float] = {}
            eef_action_spec = replace(action_spec, docs=eef_docs_from_joint_docs(action_spec.docs))
            planner = eef._planner(task_env)

            # Instantiate CodingClient first (~1ms) so it can warm up concurrently
            # with Observer (DepthPro GPU load) on the main CUDA thread.
            t_cli = time.monotonic()
            client = resources.enter_context(CodingClient())
            timings["client_init_s"] = round(time.monotonic() - t_cli, 3)

            policy = JustRUAPolicy(
                planner=planner,
                action_spec=eef_action_spec,
                observer=_GuideOnlyObserver(Observer.guide),
                client=client,
            )

            warmup_fn = getattr(client, "warmup", None)
            if _parallel_startup_enabled() and callable(warmup_fn):
                sys_msg = policy._system_message()
                tools = getattr(policy, "_tools", None)
                try:
                    # CodingClient.warmup(..., background=True) owns its worker thread
                    # and joins cleanly inside complete() and close().
                    warmup_fn(system_message=sys_msg, tools=tools, background=True)
                    timings["warmup_dispatched"] = True
                except TypeError:
                    # Fallback for warmups that do not accept background=True.
                    def _run_warmup() -> None:
                        tw = time.monotonic()
                        try:
                            try:
                                warmup_fn(system_message=sys_msg, tools=tools)
                            except TypeError:
                                warmup_fn()
                        except Exception as exc:
                            print(f"[JustRUA] background CodingClient warmup note: {exc}", flush=True)
                        finally:
                            timings["client_warmup_s"] = round(time.monotonic() - tw, 3)

                    warmup_thread = threading.Thread(
                        target=_run_warmup, name="justrua-codex-warmup", daemon=True
                    )
                    # LIFO: registered after client.__enter__, so join runs BEFORE client.close().
                    resources.callback(lambda th=warmup_thread: th.join(timeout=30.0))
                    warmup_thread.start()
                    timings["warmup_dispatched"] = True

            # Load DepthPro on the main thread (keeps CUDA/IsaacLab primary-context affinity).
            t_obs = time.monotonic()
            observer = Observer(task_env)
            timings["observer_init_s"] = round(time.monotonic() - t_obs, 3)
            resources.callback(observer.close)

            policy.observer = observer
            timings["make_policy_wall_s"] = round(time.monotonic() - t0, 3)
            policy._startup_timings = timings
            return policy

        return runner.eval_one_episode(TASK_ENV, model_client, policy_factory=make_policy)


def eval_one_episode_batch(TASK_ENV, model_client):
    if int(getattr(TASK_ENV, "num_envs", 1) or 1) != 1:
        raise ValueError("JustRUA expects one RoboDojo environment per conversation.")
    return eval_one_episode(TASK_ENV, model_client)
