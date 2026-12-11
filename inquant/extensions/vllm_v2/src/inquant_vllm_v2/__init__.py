"""Register a selectable attention backend without registering a platform."""


def register():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum, register_backend

    # InQuant 只注册 attention backend。CUDA / HCU 平台及 Worker 由各自运行时接管。
    register_backend(AttentionBackendEnum.CUSTOM, "inquant_vllm_v2.backend.InQuantBackend")
