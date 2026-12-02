# 开源免费视频生成器

上传一张照片，写一句提示词，把照片做成视频。软件本身免费、开源、不限次数。

模型是阿里开源的 **Wan 2.2 TI2V-5B**（Apache 2.0），通过 Hugging Face diffusers 调用。

## 先说清楚：免费 ≠ 无限

视频生成要显卡，**没有任何免费显卡是无限的**。本软件不收费、不限次数，
但一次能做多少条，取决于你用的免费显卡额度：

| 免费显卡来源 | 额度 | 说明 |
|---|---|---|
| Google Colab（免费） | 有限的 GPU 时间 | 实测跑不动这个 5B 模型：免费内存只有 12.7GB，加载到最后会因内存占满而崩溃；需要高内存运行时或付费方案 |
| Kaggle（免费） | 每周 30 小时 GPU | 最宽裕的免费显卡，需要 Kaggle 账号 |
| Hugging Face 免费空间 | 每天约 5 分钟 | 不用装东西，但每天只能做几条 |

额度用完就换下一个来源继续用——软件本身不拦你。

## 怎么用

### 方法一：Google Colab（不用装东西，最方便）

点这个链接（用自己的 Google 账号登录）：

**https://colab.research.google.com/github/w992789684-prog/wan2-2-colab-video/blob/main/Wan2.2-Video-Generator.ipynb**

按笔记本里的说明从上往下运行：装依赖 → 加载模型（第一次要下载约 34GB，需要几分钟）→ 打开界面，上传照片，点“生成视频”。

**注意：** 实测免费 Colab（12.7GB 内存）跑不动这个 5B 模型，轻量版（INT8/NF4）也会在加载最后因内存占满而崩溃。想免费做视频请用方法四（Hugging Face 免费空间），或在内存 16GB 以上的机器上跑。

### 方法二：Kaggle（免费 GPU 最多）

把 `Wan2.2-Video-Generator.ipynb` 上传到 Kaggle，新建 Notebook，右侧设置里把加速器改成 GPU（T4），运行即可。每周 30 小时免费 GPU。

### 方法三：自己的电脑（有 NVIDIA 显卡）

```bash
git clone https://github.com/w992789684-prog/wan2-2-colab-video.git
cd wan2-2-colab-video
pip install -r requirements.txt
python app.py
```

打开 http://localhost:7860 ，上传照片，点“生成视频”。

16GB 显存（如 T4、RTX 4060）就能跑，一段 5 秒的视频大约需要几分钟。

### 方法四：Hugging Face Spaces（一键部署）

在 Hugging Face 上新建 Space，把 `app.py` 和 `requirements.txt` 传上去，
选 Docker 或者 Gradio 类型，就能得到一个自己的网页版生成器。
免费空间每天约 5 分钟 GPU，用完等第二天。

## 文件说明

- `app.py`：Gradio 界面 + 生成逻辑，本地或服务器运行。
- `Wan2.2-Video-Generator.ipynb`：Colab / Kaggle 笔记本版，打开就能用。
- `requirements.txt`：依赖。
- `LICENSE`：MIT 开源协议。

## 常见问题

- **点生成后很久没反应？** 正常。免费 T4 生成一段 5 秒视频要几分钟，耐心等，不要重复点。
- **提示没有 GPU？** 免费额度是共享的，高峰期可能分不到显卡，等一会儿再试，或者换 Colab / Kaggle / Hugging Face 三个来源轮着用。
- **显存不够？** 把时长改短（2 秒），或者换一张小一点的照片。
- **精度是自动选的：** T4 用 float16，L4 / A100 / H100 用 bfloat16，不用手动改。
- **免费 Colab 能跑吗？** 不能。实测免费 Colab（12.7GB 内存）跑不动这个 5B 模型：原版、轻量版（FP8/INT4 和 INT8/NF4）都在加载阶段因内存占满而崩溃。想免费做视频，用 Hugging Face 的免费空间（每天约 5 分钟）或 Kaggle；内存 16GB 以上的机器也可以跑。
- **单段最长多久？** 5 秒。想要更长，把几段拼起来（正放+倒放拼成 10 秒，循环拼成几分钟）。
- **照片会不会被别人看到？** 在 Colab / Kaggle / 自己电脑上运行时，照片只在你自己的会话里，不经过任何第三方；模型文件来自 Hugging Face 官方仓库。
