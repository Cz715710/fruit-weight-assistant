# 第三方来源与许可说明

本项目的 [MIT 许可](LICENSE) 适用于团队自有代码。外部模型、数据集、论文、工具和在线服务的权利由各自权利人保留。仓库未附模型权重、第三方运行库、原始数据或用户照片原件。保留的 [Apache 2.0 许可文本](models/LICENSE-APACHE-2.0.txt) 用于相应上游材料。

## 运行工具

| 用途 | 本地可查来源及核对点 |
| --- | --- |
| 本地练习 | Python 3.11 标准库与浏览器。解释器如需另行分发，核对 PSF 条款。 |
| 测试及视觉依赖 | [测试清单](requirements-test.txt)、[Linux 依赖清单](deploy/requirements-linux-amd64.txt)。PyPI 与 PyTorch 官方 CPU 轮子。现有元数据中 pytest、PyYAML 标为 MIT，Pillow 为 MIT-CMU，NumPy、SciPy、TorchVision 含 BSD 系列条款，OpenCV、Transformers 标为 Apache 2.0。逐版核对 PyTorch 混合许可、打包的原生库、PaddlePaddle、protobuf 和 zxing-cpp。 |
| 网页验证和容器 | Node.js、Chrome、npm 上的 playwright-core，以及 Python slim、Debian、Nginx 和 Docker 工具需单独安装。分发镜像或浏览器前重新整理实际版本、许可清单和必要声明。 |
| 可选外部服务 | DeepSeek、ModelArts、商品检索等通过独立配置启用。需另核服务条款、费用、图片及对话的数据处理授权。 |

## 可选模型

| 组件和目录 | 来源及待核项 |
| --- | --- |
| 水果检测 `models/rtdetr`、分割 `models/sam2` | [PekingU RT-DETR R18vd](https://huggingface.co/PekingU/rtdetr_r18vd)、[Meta SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny)。本地模型卡均标为 Apache 2.0，取得文件前核对提交号、模型卡、NOTICE 和权重条款。 |
| 草莓与扩展果类 | [MohamedKhayat 水果 YOLOS](https://huggingface.co/MohamedKhayat/fruit-detector-yolos-base) 放在 `models/fruit-yolos`。[IDEA Research Grounding DINO Tiny](https://huggingface.co/IDEA-Research/grounding-dino-tiny) 通过 `FRUIT_OPEN_VOCAB_DIR` 指定。`fruit_open_vocab.py` 标注 Apache 2.0，需核对各自权重与训练数据许可。 |
| OCR | PaddlePaddle [PP-OCRv5 Mobile 检测](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det/tree/0d63e78e2b680928f6b1747d76a08db6e645efb7)与[识别](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec/tree/682f20538d8c086cb2128e5cfac775e6c4904e85)。本地说明标注 Apache 2.0。需核对具体下载归档、校验值和字典来源。 |
| 相对深度与苹果几何 | [Microsoft MoGe](https://github.com/microsoft/MoGe/tree/74fbce054ebed49800de42d0ad0e83495065719a)、[MoGe-2 ViT-S Normal](https://huggingface.co/Ruicheng/moge-2-vits-normal/tree/26b477f41595707c5db6770294c0d1721e8ed4ed)、utils3d 和 [WUR Elstar 扫描来源](https://doi.org/10.5281/zenodo.15635995)。径向模型元数据将扫描数据标为 CC BY 4.0。请分开核对数据、代码、衍生权重、适用范围和署名。 |
| 其他研究接口 | 依赖清单见 `mass_pair_models.py` 的 `MODEL_FILES` 和 `MODEL_PACKAGES`。CSIC Ridge、Lian DINOv2 五折、[DPF-Nutrition 代码](https://github.com/T0MYYY/nutrition5k-calorie-estimation/tree/ed37fbefd5582e7963c08c2815761ab4566cd838)、TripoSR 各自的权重、辅助代码、Nutrition5k 和 Food2K 数据条款仍需核对。未确认的工件请勿随代码分发。 |

## 数据与示例图片

- `densities.json` 仅保留运行用的三个参考常量及出处。文献包括[张彪等，2019](https://doi.org/10.3864/j.issn.0578-1752.2019.01.012)、[Zhu 等，2022](https://doi.org/10.3136/fstr.FSTR-D-21-00178) 和 [Dirpan 等，2015](https://doi.org/10.5891/jafps.41.103)。项目的来源记录将 Zhu 论文标为 CC BY-NC-SA 4.0，Dirpan 出版页未标明再分发许可。这些参考值用于计算，原论文、插图和数据表没有随代码发布。使用原始资料时请查阅对应出版条款。
- `strawberry_mass.py` 的草莓系数注明 [UC Davis 数据来源](https://doi.org/10.25338/B8V308)。`mass_router.py` 有 ECUSTFD 开发集对照摘要。请核对由数据得到的参数与统计量的使用条件。产品目录和硬币规格保留原出处，示例测试图的作者和来源见 `tests/test_fruit_open_vocab.py`，不含这些图片。
- 首页和练习中的 `web/media/citrus.webp` 为生成图片，练习数据与实拍记录分开。操作图解 `web/media/guide-1.webp` 和 `web/media/guide-2.webp` 是使用五颗橘子与白色耳机盒照片的界面示意，未附原始照片。
