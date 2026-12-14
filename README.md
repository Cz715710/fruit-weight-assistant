# 镜衡——基于多模态感知与多专家协同的智能估重系统

把水果和手边能核实尺寸的物品一起拍下。点选要买的几颗，核对标线和实际长度，就能查看单果和整单的估计重量。

[快速体验](#快速体验) · [拍摄与模型配置](开始使用.md) · [接口文档](README-api.md) · [华为云部署示例](deploy/README.md) · [MIT 许可](LICENSE)

![镜衡首页，拍照估重或上传照片](docs/home.png)

## 快速体验

用 Python 3.11 和浏览器即可体验五橘练习。无需下载权重、配置密钥或构建前端。

~~~sh
git clone https://github.com/Cz715710/fruit-weight-assistant.git
cd fruit-weight-assistant
python team_dev.py
~~~

Windows 也可双击 `team-start.cmd`。macOS 和 Linux 可将命令中的 `python` 换为 `python3.11`。

1. 打开终端打印的本机地址，点击「用这 5 颗橘子试一试」。
2. 核对示例中卡片的长边。拖动端点调整标线，点击「确认尺寸并估重」。
3. 查看总重，展开逐果明细，或返回首页重新练习。按 Ctrl+C 停止服务。

<p align="center">
  <img src="docs/reference.png" alt="手机上核对卡片的标线与长度" width="280">
  <img src="docs/result.png" alt="手机上查看五颗橘子的估重和逐果明细" width="280">
</p>

练习使用生成的示例图片和预置轮廓。练习中的重量用于演示交互，不能用来评估实拍精度。

## 使用自己的照片

实拍支持苹果、柑橘和草莓。请让完整水果与参照物靠近，尽量从正上方拍摄。选好水果后检查标线是否覆盖参照物的实际长度。当天平、托盘或包装造成高度差时，需要进一步核对尺度。实际交易请以秤读数为准。

- **本地视觉模型**　按[安装说明](开始使用.md)准备依赖和模型，在 `models/rtdetr`、`models/sam2` 下放置配置与权重。草莓检测还需要 `models/fruit-yolos`。启动命令为 `python team_dev.py --models models`。
- **可选云服务**　需要用自然语言核对参照物时，按[接口文档](README-api.md)配置服务，在启动命令后加 `--cloud`。云端功能可能发送图片局部、缩略图、对话和尺寸信息并产生费用。请使用可授权处理的照片。
- **本地记录**　开发启动器只监听回环地址。订单和图片存入 `local-data/team/`，请勿提交该目录。多人部署前应配置访问控制与数据隔离。

可选扩展模型的根目录由 `FRUIT_MASS_MODELS_ROOT` 指定。托管数据服务的配置见 [RDS](deploy/RDS.md) 和 [DCS](deploy/DCS.md)。本地体验无需开通云服务。

## 从照片到重量

| 环节 | 项目实现 |
| --- | --- |
| 选果 | [视觉适配](vision_adapter.py)提取果实轮廓，[选果逻辑](fruit_selection.py)保留用户圈定的目标。 |
| 标定 | [参照助手](reference_assistant.py)组织候选和对话。用户确认参照物与长度后，以标线的像素长度计算比例。 |
| 估重 | [模型路由](mass_router.py)按果类与证据选择方法。[草莓估重](strawberry_mass.py)按长短轴换算重量，[多视角处理](multiview.py)用于补充可用的侧面证据。 |
| 复核 | [订单服务](orders.py)记录估重与实称结果。[网页](web/order.html)提供逐果查看、标线调整和历史记录。 |

## 开发与测试

在独立的 Python 虚拟环境中执行以下命令。部分模型测试需要另行准备样本和权重。

~~~sh
python -m pip install -r requirements-test.txt
python -m pytest tests -q -rs
python design-system/export_tokens.py --check
node --test
~~~

浏览器回归还需要 Node.js、Chrome 和 playwright-core。检查脚本会建立临时数据库，不读取个人订单。

~~~sh
npm install --no-save --package-lock=false playwright-core@1.66.0
python tests/check_workspace.py
~~~

开发者可从[界面设计规范](design-system/MASTER.md)、[网页入口](web/order.js)和[后端入口](server.py)开始。提交更改请参考[协作说明](CONTRIBUTING.md)。

## 许可和来源

团队自有代码按 [MIT 许可证](LICENSE) 发布。模型权重、原始数据集、私人照片和云服务凭据未随仓库分发。外部依赖和研究数据各有自己的使用条件，详见[第三方来源](THIRD_PARTY.md)。
