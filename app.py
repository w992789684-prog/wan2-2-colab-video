"""开源免费视频生成器 —— 把照片做成视频。

模型：阿里 Wan 2.2 TI2V-5B（Apache 2.0），通过 Hugging Face diffusers 调用。
运行环境：任何有 NVIDIA 显卡的机器，或 Google Colab / Kaggle 的免费 GPU。

用法：
    pip install -r requirements.txt
    python app.py
然后打开 http://localhost:7860 ，上传照片，点“生成视频”。

免费说明：本软件本身不收费、不限次数。但视频生成要显卡，免费显卡都有上限
（Colab 免费 GPU、Kaggle 每周 30 小时免费 GPU、Hugging Face 免费空间每天几分钟）。
额度用完就换下一个免费来源继续用。
"""

import random
import time

import gradio as gr
import torch
from diffusers import AutoencoderKLWan, AutoModel, BitsAndBytesConfig as DiffusersBitsAndBytesConfig, WanPipeline
from diffusers.utils import export_to_video
from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig, UMT5EncoderModel

MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"

PROMPT_DEFAULT = (
    "Do not change the original photo. The people stay exactly as they are: "
    "same faces, same bodies, same outfits. Gentle natural motion, hair moves slightly, "
    "eyes smile and blink, warm indoor light, cozy home feel, cinematic, photorealistic. "
    "No text, no watermark."
)

NEGATIVE_DEFAULT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
    "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def load_pipeline():
    """加载模型。第一次运行要从 Hugging Face 下载约 34GB，请耐心等几分钟。

    轻量版：用 bitsandbytes 量化加载（主模型 INT8、文本编码器 NF4），内存占用约 11GB，
    免费 Colab（12.7GB 内存）也能跑；画质比原版略低一点。
    """
    if not torch.cuda.is_available():
        raise SystemExit("没有找到 GPU。请在有 NVIDIA 显卡的机器上运行，"
                         "或在 Colab / Kaggle 里把运行时类型改成 GPU 再运行。")
    print("正在加载 VAE（float16，省内存）...")
    vae = AutoencoderKLWan.from_pretrained(MODEL_ID, subfolder="vae", dtype=torch.float16)
    print("正在加载主模型（INT8 量化）...")
    # 精度自适应：T4（算力 7.5）没有 bf16 硬件加速，用 float16；L4/A100/H100 等用 bfloat16
    major, _ = torch.cuda.get_device_capability()
    dtype = torch.bfloat16 if major >= 8 else torch.float16
    print("GPU：", torch.cuda.get_device_name(0), "，精度：", dtype)
    transformer = AutoModel.from_pretrained(
        MODEL_ID, subfolder="transformer",
        quantization_config=DiffusersBitsAndBytesConfig(load_in_8bit=True), dtype=dtype)
    print("正在加载文本编码器（NF4 量化）...")
    text_encoder = UMT5EncoderModel.from_pretrained(
        MODEL_ID, subfolder="text_encoder",
        quantization_config=TransformersBitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16), dtype=dtype)
    pipe = WanPipeline.from_pretrained(
        MODEL_ID, vae=vae, transformer=transformer, text_encoder=text_encoder, dtype=dtype)
    # 16GB 显存（如免费 T4）也能跑：不用的部分放到内存里
    pipe.enable_model_cpu_offload()
    try:
        pipe.enable_vae_tiling()
    except Exception as e:
        print("VAE tiling 不可用，跳过：", e)
    print("模型加载好了。")
    return pipe


def fit_size(img, max_side=832):
    """按照片比例缩放，最长边 832 像素，宽高都是 16 的倍数。"""
    w, h = img.size
    scale = max_side / max(w, h)
    w2 = max(16, int(round(w * scale / 16)) * 16)
    h2 = max(16, int(round(h * scale / 16)) * 16)
    return w2, h2


pipe = load_pipeline()


def generate(image, prompt, negative_prompt, duration, steps, seed):
    if image is None:
        raise gr.Error("请先上传一张照片")
    prompt = (prompt or "").strip() or PROMPT_DEFAULT
    width, height = fit_size(image)
    num_frames = int(duration * 16) + 1  # 16fps，帧数必须是 4n+1
    if seed is None or int(seed) < 0:
        seed = random.randint(0, 2**31 - 1)
    generator = torch.Generator(device="cuda").manual_seed(int(seed))
    t0 = time.time()
    try:
        output = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=image,
            height=height,
            width=width,
            num_frames=num_frames,
            num_inference_steps=int(steps),
            guidance_scale=5.0,
            generator=generator,
        ).frames[0]
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise gr.Error("显存不够了。试试把时长改短（2 秒），或者换一张小一点的照片，再点生成。")
    path = f"/tmp/wan2_2_{int(time.time())}.mp4"
    export_to_video(output, path, fps=16)
    used = (time.time() - t0) / 60
    info = f"已生成 {duration} 秒（{width}x{height}，{num_frames} 帧），用时约 {used:.1f} 分钟，种子 {seed}。"
    return path, info


with gr.Blocks(title="开源免费视频生成器") as demo:
    gr.Markdown(
        "## 开源免费视频生成器\n"
        "上传照片，点生成，视频就在显卡上做出来。\n"
        "本软件免费、开源、不限次数；显卡用免费额度（Colab / Kaggle / Hugging Face），额度用完换个来源继续。"
    )
    with gr.Row():
        with gr.Column():
            img = gr.Image(label="照片", type="pil")
            prompt = gr.Textbox(label="提示词（英文效果最好）", value=PROMPT_DEFAULT, lines=4)
            neg = gr.Textbox(label="反向提示词", value=NEGATIVE_DEFAULT, lines=3)
            with gr.Row():
                dur = gr.Slider(2, 5, value=3.5, step=0.5, label="时长（秒）")
                steps = gr.Slider(20, 50, value=40, step=1, label="步数（越高越细，也越慢）")
            seed = gr.Number(label="种子（-1 = 每次随机）", value=-1, precision=0)
            btn = gr.Button("生成视频", variant="primary")
        with gr.Column():
            video = gr.Video(label="生成的视频")
            info = gr.Textbox(label="状态", interactive=False)
    btn.click(generate, inputs=[img, prompt, neg, dur, steps, seed], outputs=[video, info])

if __name__ == "__main__":
    demo.queue(max_size=5)
    demo.launch(server_name="0.0.0.0", server_port=7860)
