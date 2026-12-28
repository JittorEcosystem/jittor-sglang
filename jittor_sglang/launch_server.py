"""Start the pinned server with Jittor using the upstream server arguments."""


def main():
    import os
    import sys

    from sglang.launch_server import (
        kill_process_tree, load_plugins, prepare_server_args, run_server,
    )

    from sglang.srt.arg_groups.model_override_base import resolving_view

    load_plugins()
    args = prepare_server_args(sys.argv[1:])
    try:
        args.resolve_once()
        cfg = resolving_view(args)
        if not cfg.encoder_only and not cfg.use_ray and cfg.return_hidden_states_mode in ("last", "full"):
            from jittor_sglang.runtime import _enable_http_contract

            _enable_http_contract()
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ in ("__main__", "__mp_main__"):
    # Spawned SGLang workers import this module again before unpickling
    # server objects. They need the same registrations as the parent.
    import jittor
    from jittor_sglang.runtime import enable_runtime

    enable_runtime()
    if __name__ == "__main__":
        main()
