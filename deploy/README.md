# 华为云部署示例

以下步骤供自建环境参考，按需选择服务并核对计费。仓库未连接任何生产站点。

本目录提供 Linux CPU 容器、HTTPS 评审入口、发布验收和脱敏导出工具。源码包未附权重。需要在构建前自行准备 RT-DETR、SAM 2、草莓检测用的水果 YOLOS 和 PP-OCRv5 Mobile 的本地权重。默认估重配置为未校准的演示配置。评审启动时使用独立数据卷，评审账号共享其中的记录和照片。云端地址、码道开发任务和发布运行号由团队实际操作生成。

## 1　用码道完成一项真实开发变更

团队在华为云码道 IDE 中生成了 `competition/codearts_check.py`。该脚本只读检查 `/api/health`、`/order.html` 和页面引用的交互资源，输出结构化结果，且按通过或失败返回进程退出码。复测时使用当前应用服务实际输出的地址。

~~~sh
python3 competition/codearts_check.py http://127.0.0.1:8797
~~~

码道 IDE 的任务记录与本机复测用于说明开发过程。CodeArts Deploy 运行号和 ECS 验收记录由实际发布单独产生。

## 2　把评审应用部署到专用 ECS

以下命令适用 x86_64 Linux ECS。准备 Docker Engine、支持 `up --wait` 的 Compose、Nginx、htpasswd 和可解析到 ECS 弹性公网 IP 的评审域名及 TLS 证书。建议从 4 vCPU、8 GiB 内存和 15 GiB 可用磁盘空间开始，实际推理时延需在目标机测量。在华为云中国大陆节点向互联网开放网站前，完成适用的备案流程。安全组允许评审来源访问 TCP 443，仅允许管理来源访问 SSH。容器的 8765 映射到主机回环地址。[ECS 安全组](https://support.huaweicloud.com/usermanual-ecs/zh-cn_topic_0140323157.html) · [备案流程](https://support.huaweicloud.com/usermanual-icp/zh-cn_topic_0000002127712329.html)

1. 在 CodeArts 项目中为 ECS 配置 Linux 主机集群和部署环境。将固定版本的发布制品解压到目标机的指定发布目录。发布根目录应包含 `server.py`、`web/`、`deploy/`、`models/{rtdetr,sam2,fruit-yolos,ppocrv5}/`。先核对制品 SHA-256 再解压。容器构建上下文由 Dockerfile 旁的忽略规则筛选，只复制应用、静态材料、模型和配置，部署数据卷独立初始化。
2. 按官方说明登录码道并启用 CodeArts 工具链插件，在本机完成 KooCLI 授权。通过 codearts-deploy-env-management 查询目标集群和环境，使用 codearts-deploy-orchestration 创建部署应用、编排执行步骤并启动任务。示例需求为“在所选项目与现有 ECS 环境创建 fruit-review 部署应用，固定发布提交，按本文件的构建与健康检查步骤执行一次；返回运行号、部署状态和健康检查结果”。执行前在编排页核实目标环境与命令。凭据使用云端凭据管理或本机受保护配置。[华为云部署技能](https://support.huaweicloud.com/usermanual-deployman/deployman_hlp_4004.html) · [码道技能指南](https://support.huaweicloud.com/usermanual-codeartsagent/codeartsagent_ug_0024.html)
3. 在发布根目录运行以下命令，将示例 `PUBLIC_ORIGIN` 换成精确的评审 HTTPS 源地址，末尾省略斜杠。容器构建需要基础镜像源、Debian 软件源、PyPI 和 PyTorch CPU 轮子源，Python 包索引可用 `PIP_INDEX_URL` 指向团队许可的镜像。容器健康后，脚本检查订单 API 和网页静态资源，运行 RT-DETR 和 SAM 2 检查苹果样图的果实掩膜，并用合成小票验证 OCR 读到净重 680 g。脚本返回 0 表示这些检查通过。[CodeArts Deploy 执行 Docker 命令](https://support.huaweicloud.com/usermanual-deployman/deployman_hlp_00048.html)

~~~sh
# 两张图均由操作者在仓库外自备。请使用有权处理且不含个人信息的测试素材。
export FRUIT_APPLE_TEST_JPEG=/path/to/single-apple.jpg
export FRUIT_RECEIPT_TEST_JPEG=/path/to/synthetic-receipt-680g.jpg
PUBLIC_ORIGIN='https://review.example.org' sh deploy/release.sh
~~~

采用 SWR 时，在能访问依赖源的 Linux x86_64 构建机以 `docker build -f deploy/Dockerfile -t fruit-review:RELEASE .` 构建。将 `RELEASE` 替换为发布版本。从 SWR 控制台取得登录凭据和仓库地址，通过受保护的凭据配置登录，将镜像打标签、推送到私有仓库并记录推送的摘要。在 ECS 上准备同版部署文件，按上例在仓库外配置两张验收图，授权拉取镜像。举例将 `FRUIT_IMAGE` 设为控制台返回的 `仓库/组织/镜像@sha256:摘要` 后执行 `PUBLIC_ORIGIN='https://review.example.org' sh deploy/release.sh --pull`。回滚时将 `FRUIT_IMAGE` 恢复为前一次通过验收的摘要，保留评审数据卷。[SWR 推送镜像](https://support.huaweicloud.com/usermanual-swr/swr_01_0011.html)

果实检测和分割采用本地权重，上线前仍需用真实场景样本验证。当前参照目录中可手动选择参照物并输入实测长度，已登记模板自动匹配需要实物模板图和标定几何。开启云场景或参照建议时，在 CodeArts 的秘密参数中配置相应 API 凭据。基础评审可以使用离线流程。

需要展示 MoGe-2 可见点云及研究双模型路由时，将核验过许可证、摘要和来源的独立模型包解压到 ECS。包根目录包含下列布局。设置 `FRUIT_EXTRA_MODELS_DIR` 为包根的绝对路径，再运行同一个发布命令。附加 Compose 只读挂载该目录，验收要求 `/api/config` 的 `mass_pair.available` 为真。保留原始目录名，供研究推理脚本定位模型和依赖。评审仅使用已核对的模型组合，无需额外开放联网下载。

~~~text
moge2_probe/model.pt
moge2_probe/MoGe-74fbce054ebed49800de42d0ad0e83495065719a/
moge2_probe/utils3d-moge-62f09d58509485564e24d5d9f6aac9ee9ebc0c37/
apple-3d-weight/geometry_weight.py
apple-3d-weight/mesh_weight.py
apple-specialist/neural/apple_radial.py
apple-specialist/neural/apple_radial_cpu.pt
~~~

若要展示实测校准模型，在 Compose 为 app 增加只读挂载，将冻结的模型 JSON 映射到 `/config/model.json`，在现有 `command` 列表末尾追加 `--model` 和 `/config/model.json`。重新部署后核对 `/api/config` 的版本及 `calibrated`。

## 3　让受邀评委通过 HTTPS 试用

将 review.nginx.conf 安装到主机 Nginx 的 http 配置范围，替换示例 server_name、证书链和私钥路径。为每位评委设置单独的临时账号。下面是 Ubuntu/Debian 使用 www-data 作为 Nginx 工作进程组时的例子。密码由 htpasswd 在终端交互读取，首次建文件使用 -c，追加账号只用 -B。使用其他系统时改为该主机实际的工作进程组。

~~~sh
sudo htpasswd -Bc /etc/nginx/fruit-review.htpasswd reviewer01
sudo chown root:www-data /etc/nginx/fruit-review.htpasswd
sudo chmod 640 /etc/nginx/fruit-review.htpasswd
sudo nginx -t
sudo systemctl reload nginx
~~~

认证覆盖首页、静态文件、所有 API 与图片。代理保留浏览器的 Origin，后端通过 --public-origin 验证精确的 HTTPS 来源。使用此选项前，可运行 python server.py --help 核对发布版本。用手机登录评审专用地址，依次访问合成练习、历史记录及一条练习图片。现场演示只上传团队有权展示且不含人脸、姓名、摊位编号等信息的图片。评审结束后撤销临时账号。

从评审网络运行以下命令。脚本先确认页面、订单列表和示例照片的未认证请求返回 401，再提示输入评审密码并检查接口及静态资源。用浏览器打开示例，确认参照物和实测长度、完成估重及保存，再从历史回看。在目标 ECS 记录镜像摘要、CodeArts 运行号、时间、健康和 OCR 输出，以及一份不含凭据的 HTTPS 验收截图。

~~~sh
python3 deploy/smoke.py --base-url 'https://review.example.org' --reviewer reviewer01
~~~

## 4　将脱敏汇总单独归档到私有 OBS

在实验机完成 study.py score 后，评分目录会含 summary.csv、paired.csv 和 score_manifest.json。选择所需的一份或两份 CSV，在本地生成待归档副本。脚本只保留汇总数值、已知方法名和来源标记，会过滤自由文本和其他字段。输入目录中的评分清单用于确定 real 或 synthetic。来源取决于团队对原始实验的如实记录。允许归档的单个文件是脱敏副本 summary.csv 或 paired.csv。

~~~sh
python deploy/prepare_archive.py results/summary.csv --out archive-stage
python deploy/prepare_archive.py results/paired.csv --out archive-stage
~~~

先在 OBS 控制台创建私有桶，开启阻止公共访问，将写权限限制到本次评审前缀。团队在自己的授权环境配置 obsutil，选择与桶一致的区域和终端节点。以下示例上传真测汇总。将桶名、批次键及文件名替换为实值；练习数据相应使用 archive-stage/synthetic 和 review/synthetic 前缀。逐个显式指定文件，可以只上传其中之一。无需创建面向公网的对象链接。[华为云 obsutil 上传对象](https://support.huaweicloud.com/utiltg-obs/obs_11_0013.html)

~~~sh
obsutil cp archive-stage/real/summary.csv obs://YOUR-PRIVATE-BUCKET/review/real/RUN-ID/summary.csv -acl=private
obsutil stat obs://YOUR-PRIVATE-BUCKET/review/real/RUN-ID/summary.csv
~~~

在只读授权终端下载该对象到新的验证目录，与 prepare_archive.py 输出的 SHA-256 对照，保留对象键、实际上传时间和摘要。数据库、模型训练编号、逐果明细、照片、任务导出原表与密钥保留在团队受限环境。OBS 归档可单独验收，ECS 页面演示无需 OBS 凭据。
