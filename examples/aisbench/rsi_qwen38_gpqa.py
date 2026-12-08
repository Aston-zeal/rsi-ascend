from ais_bench.benchmark.models import VLLMCustomAPIChat
from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content

models = [
    dict(
        attr="service",
        type=VLLMCustomAPIChat,
        abbr="rsi-qwen38-gpqa",
        path="/data/rsi-ascend/models/Qwen3.8-Flash-Next-w4a8",
        model="qwen38-flash-next-a3-pd",
        request_rate=0,
        retry=2,
        host_ip="127.0.0.1",
        host_port=25570,
        max_out_len=2048,
        batch_size=8,
        trust_remote_code=True,
        generation_kwargs=dict(
            temperature=0,
            top_p=1.0,
            seed=1234,
            enable_thinking=False,
        ),
        pred_postprocessor=dict(type=extract_non_reasoning_content),
    )
]
