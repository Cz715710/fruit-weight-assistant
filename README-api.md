# 菜市场估重助手 · 本地接口

本机交付使用 Python 3.11。运行环境及模型配置见 `开始使用.md`。在本目录运行以下命令，估重首页为 `http://127.0.0.1:8765/`，原整单地址 `/order.html` 也可访问。团队采集用的单果测量台仍可直接访问 `/index.html`。默认只接受本机连接。

```text
python server.py --host 127.0.0.1 --port 8765 --data-dir data
```

可通过 `--model model.json` 加载开发集训练导出的配置。默认模型的 `calibrated` 为 `false`，返回的克数仅供演示。服务启动时读入模型，新建任务时保存完整参数快照，之后重启或改用其他模型都不影响已有任务。

## 操作顺序

1. 创建任务并注明现场采集 `real` 或合成练习 `practice`。每颗实物独立编号。
2. 提交同一颗果实的顶视照片。请在果实所测截面处放置已知长度参照物。两条果实线分别沿正交的长轴和短轴测量。侧视需要横宽和垂直高度。所有像素距离应来自提交的那张 JPEG 的本身像素坐标。若前端缩放了照片，应同步转换全部标线坐标。
3. 服务返回 `locked`、`need_side`、`need_reference` 或 `stopped`。需要侧图时提交 `side`，需要参照时补交 `top`。每个任务最多接受两张照片；补参照成功后按有效顶视图锁定预测。果实不受支持、身份不确定，或唯一一次补拍后参照仍不足，都会停止任务。传输和格式校验失败不占用拍摄次数。
4. 预测锁定后揭秤，录入去皮净重。原预测和原观测均保留。练习记录从创建到复核一直带有 `mode: practice`，汇总真实实验时需剔除全部练习记录。

## API

所有 POST 均使用 `Content-Type: application/json`。写入和图片保存共用一个 SQLite 事务。除创建以外，写请求必须携带 `request_id`。建议每次新操作生成一个 UUID，网络重试复用原值以及原请求正文。相同请求返回第一次写入的响应，复用同一编号提交其他内容返回 HTTP 409。创建也支持可选的 `request_id`，建议提供以避免重复建档。返回初始响应时任务可能已有进一步变化，可直接查询任务。

| 方法与路径 | 用途 / 请求 |
| --- | --- |
| GET /api/health | 返回服务和数据库的可用状态 `{"ok":true}`。 |
| GET /api/config | 当前版本 `version`、实测校准标识 `calibrated`、支持品种及模型来源。 |
| POST /api/tasks | `{"mode":"real","object_id":"A-001","policy":"candidate","request_id":"create-1"}`。策略可选 `candidate` 或 `rule`。 |
| GET /api/tasks | `{"tasks":[...]}`，按创建时间倒序列出任务和观测元数据。 |
| GET /api/tasks/{id} | 返回单个任务。 |
| POST /api/tasks/{id}/observe | 提交首张顶图或服务要求的一次补拍。请求格式见下方。 |
| POST /api/tasks/{id}/stop | `{"request_id":"stop-1"}`。可从任一采集中状态主动停止。 |
| POST /api/tasks/{id}/verify | `{"request_id":"verify-1","weight_g":174.2}`。只接受已锁定任务。 |
| GET /api/tasks/{id}/images/{1或2}.jpg | 读取所选任务的一张原图。取观测记录中 `image_url` 即可。 |

观测请求格式如下。将 `<JPEG的Base64>` 替换为实际文件数据，单张上限 5 MiB。顶视参照长度为 50 mm、像素长度为 100 px 时，140 px 的果实线对应 7 cm。

```json
{
  "request_id": "top-1",
  "view": "top",
  "supported": true,
  "same_object": true,
  "reference_ok": true,
  "image_data": "data:image/jpeg;base64,<JPEG的Base64>",
  "measurement": {
    "reference_mm": 50,
    "reference_px": 100,
    "width_px": 140,
    "height_px": 134
  }
}
```

`supported`、`same_object`、`reference_ok` 由操作者核对后提交。首张表示确认选定的苹果，补拍表示确认与首张属于同一实物。任一项为 `false` 时可不填 `measurement`，照片仍会随任务保存。在已录入的有效观测中，`dimensions_cm` 表示两条尺寸线转换后的厘米数。服务只使用提供的人工标注计算尺寸。

写接口直接返回任务。新建为 HTTP 201，成功更新为 200。任务的 `prediction_g` 在锁定前为空，`truth_g` 和 `error_g` 在揭秤之前为空，`error_g` 为绝对克差。任务还包含 `model_version`、`calibrated`、`followups_used`、`observations` 和 UTC 时间。错误响应为 `{"error":"原因"}`，状态冲突为 409、图像过大为 413、请求类型错误为 415。

## 整单 API（手机主链）

### 实拍参照的重新选择

新实拍单使用 `reference_policy=deepseek`。参照对话在 `POST /api/orders/{id}/reference-assist` 中进行。首次 `mode=guided` 传空消息、当前照片的 `capture_token`、新的 `request_id` 和 `cloud_consent=true`。后续请求携带上次返回的 `selection_revision`。没有选中候选的旧记录可用最近一次 `guidance.id` 发起换边或画线。失败重试使用同一份请求。

| 意图 | 补充字段 | 结果 |
| --- | --- | --- |
| 重新查看当前照片 | `mode=guided`、`find_another=true` | 排除上一对象，独立选择，用户核对后方可继续 |
| 手动画新线 | `mode=guided-confirm`、`draw_new=true`、`line=[[x1,y1],[x2,y2]]` | 使用上传图像的像素坐标，即使当前没有候选也可请求视觉核对 |
| 微调当前边 | `mode=guided-confirm` 和 `line` | 检查新端点，拒绝越界及不足 8 像素的线 |
| 确认候选 | `mode=guided-choice` | 消除当前选择歧义，缺尺寸时继续追问 |
| 核对高低差换算 | `mode=guided-plane` | 只确认服务端保存的当前换算值，不能提交长度，仍需单独确认估重 |

DeepSeek 可以连续追问。页面保留最近 24 轮，模型只接收同一张照片、当前标线同一段对话中最近 10 条用户消息及必要的问题上下文。选中标线和确认估重是两个独立步骤。追问不会提交估重。参照页地址片段 `#reference/{id}` 只恢复已保存的对话，不会自动重发图片。

整件尺寸沿用 `auto_spec` 与 `confirmed_spec`。零件需完整跨越指定方向，并由同款厂商页面在同一行列明部件、方向和数值。核对 `component_spec` 后向 `/reference` 提交 `confirmed_component=true`。没有对应规格时可继续补充型号、实测长度或更换参照。

支承面不明时不能估重。异面时禁止直接套用原长。近似俯拍、两平面平行且有依据时，服务端根据镜头到参照线的距离 D、高差 h 和参照原长 L 提议等效长度。水果所在平面更靠近镜头时用 L × (D − h) / D，反之用 L × (D + h) / D。当前实现限定 D 在 100 至 3000 毫米之间，h 大于 0 且不超过 D 的 20%。这是产品的保守限制，单张照片无法保证精确恢复深度。任一条件缺失就继续追问或换参照。

用户先核对 `plane` 的原长、方向、间距与换算值，用 `guided-plane` 确认。再单独点击估重，向 `/reference` 提交最新 `capture_token`、`reference_id`、`selection_revision`、新 `request_id` 和 `confirmed_plane=true`。换图、改线或补充对话后需再次核对。没有可用标线时可以另选参照。虚线区域仅供指认。

| 方法与路径 | 用途 / 请求 |
| --- | --- |
| GET /api/references | 返回已登记普通参照物、目录版本和校准说明。 |
| POST /api/orders | `{"mode":"real","order_id":"ORDER-001","species":"apple","primary_shape":"revolved","unit_price_per_kg":12.5,"request_id":"order-create-1"}`。单价可空。 |
| GET /api/orders/summary | 历史列表，按新建顺序从新到旧返回 `{"orders":[...]}`。每项仅含 `id`、`order_id`、`mode`、`status`、`species`、`detected_species`、`created_at`、`prediction_g` 和 `has_photo`。 |
| GET /api/orders | 兼容原客户端，返回完整整单列表 `{"orders":[...]}`。 |
| GET /api/orders/{id} | 单个整单。 |
| POST /api/orders/{id}/capture | 提交首图、一次侧图或斜视核对图。新流程发送 `multi_view:true`，同一张 JPEG 作为新增视图时返回 409。 |
| POST /api/orders/{id}/specs | 用当前 `capture_token` 和照片候选的 `reference_id` 查询规格，见下文。 |
| POST /api/orders/{id}/surface | 读取已保存视图，按 `image_index` 和 `instance_id` 生成相对尺度点云。参照物查询改用 `reference_id` 并附当前 `capture_token`。 |
| POST /api/orders/{id}/clues | 按 `capture_token`、`reference_id` 与 `request_id` 对当前原图的整件参照执行本地 OCR、条码与可选本地图库检索。返回 `reference_region`、`photo_clues` 和 `visual_search`。 |
| POST /api/orders/{id}/reference | `{"request_id":"scale-1","capture_token":"<当前照片令牌>","reference_id":"ref-1","length_mm":170,"same_plane":true}` 确认手量边。用目录规格时发送 `spec_id`、`confirmed_spec:true`，省去 `length_mm`。 |
| POST /api/orders/{id}/alignment | `{"request_id":"pairs-1","capture_token":"<侧图令牌>","pairs":[{"base_id":"i1","view_id":"s1"}]}`。完整确认本次可见果实的一对一关联。 |
| POST /api/orders/{id}/mass-route | `{"request_id":"pair-1"}`。读取已保存首图，返回含 `mass_route` 的订单。 |
| POST /api/orders/{id}/close | `{"request_id":"close-1","currency":"CNY"}`。用当前可信图像锁定预测与证据，并生成结算记录。可附已确认的 `merchant_declared_g`。使用双模型结果时附有效 `mass_route_token`。 |
| POST /api/orders/{id}/documents | `{"request_id":"receipt-1","kind":"receipt","image_data":"data:image/jpeg;base64,..."}`。`kind` 可为 `receipt` 或 `scale`。保存图片并返回读数候选。 |
| POST /api/orders/{id}/verify | `{"request_id":"verify-1","gross_g":520,"tare_g":20,"verification_source":"independent_scale","tare_measured":true}`。锁定后保存独立去皮复称。 |
| POST /api/orders/{id}/amend-verify | 与 `verify` 同字段并补 `reason`，追加更正版本。 |
| 保存与实称的版本校验 | `close`、`verify`、`amend-verify` 可传最近读取的 `expected_updated_at`。普通保存同时传 `expected_prediction_g`。放弃待确认的侧面补拍、保留首图时传 `expect_side_capture_token`。已使用双模型时须携带相应的 `mass_route_token`。收到 409 后重新读取并核对记录，断网重试沿用同一个 `request_id` 和原请求体。 |
| POST /api/orders/{id}/audio | `{"request_id":"audio-1","instance_id":"i1","audio_data":"data:audio/wav;base64,..."}`。现场订单选中一颗可见果实，上传最多 4 MiB PCM WAV，返回质控与谱特征。 |
| POST /api/orders/{id}/stop | 结束未锁定订单。 |
| GET /api/orders/{id}/images/{1、2或3}.jpg | 首图、侧图或斜视图。 |
| GET /api/orders/{id}/documents/{document_id}.jpg | 读取同单的票据、秤屏或规格特写。 |
| GET /api/orders/{id}/audio/{record_id}.wav | 读取同单的实际上传录音。 |

历史页优先请求 `/api/orders/summary`。服务只查询已保存的字段和首图是否存在，不读取照片内容，也不重新运行历史模型。`detected_species` 取最近一次观察的识别品类，缺失时为 `null`。仅 `locked` 或 `verified` 整单的 `prediction_g` 可返回已保存的克重，其余均为 `null`。仅在 `has_photo` 为 `true` 时加载 `/api/orders/{id}/images/1.jpg`。打开某条记录时再用 `id` 请求整单详情。

`GET /api/config` 的 `density_catalog.version` 与 `density_catalog.choices` 用于建单页面。创建整单时可传已确认的 `density_reference_id`，例如 `apple-fuji-zhu2022`。指定品类时，若选项不属于该品类，返回 422。自动品类模式按实际识别出的品类选用密度。如果它与已填品种冲突，结果的 `density.selection.basis` 为 `species_default_mismatch`。

`draft.density` 和 `locked_evidence.density` 记录目录版本、条目 ID、g/mL 值、选用依据、文献定位、适用条件及独立校准标记。文献的 `group_mean_range_g_ml` 描述作者报告的组均值范围。克重显示仍用整单几何估计。历史记录按其保存的密度读取，早期订单可能没有目录版本和选用依据字段。辅助资料放在 `densities.json` 的文献分组、储藏对照、外部逐果配对和研究索引中。

人工确认证据：

```json
{
  "request_id": "capture-1",
  "stage": "first",
  "analysis": "manual",
  "image_data": "data:image/jpeg;base64,<JPEG的Base64>",
  "evidence": {
    "reference": {"reference_id": "iso-id1-card-long", "reference_length_px": 400},
    "instances": [
      {"instance_id": "i1", "mask": [[420,360],[650,420],[600,650],[380,610]], "occluded": false, "occluded_side": "none"}
    ],
    "quality": {"focus_ok": true, "exposure_ok": true}
  }
}
```

`analysis:"manual"` 的 `reference_id` 来自 `references.json`。服务用登记长度换算。原版两图协议要求侧图沿用首图实例 ID。新协议以 `multi_view:true` 提交 `first`、`side` 或 `oblique`，按视图独立估尺度，由服务配对局部 ID。首图接受后为 `awaiting_choice`。有疑问的侧图可进入 `need_alignment`。当前可信估重可随 `close` 锁定。斜视图当前用于一致性核对。

手机界面创建现场订单时使用 `species:"auto"`，拍照时提交 `analysis:"auto"`、`suggest_references:true` 和 `image_data`。HTTP 422 的 `vision_status:"reference_selection"` 带有 `reference_options` 和 `detected_instances`。有可用候选时，响应和最新的观察记录同时包含 `capture_token`。用该令牌确认尺寸后，服务端在原图识别证据上计算整单估重。换照片后旧令牌失效。一次确认的重复请求沿用原 `request_id`。

`specs` 支持 `brand`、`model`、`sku`、`barcode`、`product_url`、`layer` 和 `edge`。`layer` 可为 `product | packaging | shipping_package`，`edge` 可为 `length | width | height | depth | diameter`。每条返回 `id`、`match_strength`、`usable`、`source_url`、`source_id`、`sku` 及原始值、原单位和毫米值。本地线索提取只在设备上解码选区或特写，条码用于识别。确认 SKU、物理边和层级后，当前候选中 `usable:true` 的规格才可用于当前照片的尺度。

整件候选带 `measurement_scope:"whole"`、原图像素 `object_box:[x1,y1,x2,y2]` 及 `polygon`。`/clues` 从服务器保存的照片与轮廓读图。旧订单的待确认候选或只覆盖局部的候选，可以实测当前标线。`/clues` 对这些候选返回 422，`/specs` 的整件规格标为 `usable:false`。

规格查询可用 `detail_images` 传入最多三张 data URL JPEG，每张最多 2 MiB。旧客户端的单个 `detail_image` 仍可用。逐图信息见 `photo_clues.photos`，重复文件按 SHA-256 合并。身份冲突返回 `identity_conflict`。特写可以帮助核对型号并留存 `detail_evidences`，估重的像素线来自当前测量图。

本地相似检索读取 `FRUIT_REFERENCE_GALLERY` 指定的本地清单。例如 `{"items":[{"id":"kb-1","label":"团队实物样品","sku":"型号或SKU","images":["photos/front.jpg","photos/side.jpg"]}]}`。候选包含局部匹配数和覆盖等证据，结果是找同款线索。

需要外部图搜时，服务端显式设置 `FRUIT_EBAY_IMAGE_ENABLED=1`、`FRUIT_EBAY_APP_ID`、`FRUIT_EBAY_CLIENT_SECRET`，可选 `FRUIT_EBAY_MARKETPLACE_ID`，默认 `EBAY_US`。客户端须独立提交 `market_image_consent:true` 和 `market_image_index`，索引指向一张单独参照特写。适配器将该张 JPEG 去除元数据后发送，结果仅返回相似候选标题、商品 ID 和链接。当前已验证离线传输契约，生产授权和实际返回待核。淘宝跨境供货平台另有面向供货商品池的按图找同款接口，需具备渠道资质。[eBay Browse 接口](https://developer.ebay.com/api-docs/master/buy/browse/openapi/3/buy_browse_v1_oas3.json) · [淘宝跨境供货接入指南](https://developer.alibaba.com/docs/doc.htm?articleId=120906&docType=1&treeId=735)

`surface` 仅读取订单内已保存的照片和轮廓，返回 `available`、归一化 `points`、逐点 `colors`、模型和图像 SHA-256。表面预览在独立本机进程推理，点位仅覆盖选区内的有效预测像素。该请求不写入估重、体积或结算。可选的 `expanded_recognition:true` 用于自动档首图，运行 Grounding DINO 与 SAM 2，返回 `recognition_only` 的待核对候选和轮廓。

淘宝卖家适配器默认停用。只有设置 `FRUIT_TAOBAO_ENABLED=1` 并在运行环境提供适用卖家授权的 `FRUIT_TAOBAO_APP_KEY`、`FRUIT_TAOBAO_APP_SECRET`、`FRUIT_TAOBAO_SESSION` 时才真实查询。授权接口主要用于拿商品、SKU 和身份线索，匹配后的规格仍需本地可核验的厂家证据。无法访问时返回 `provider_unavailable` 或 `rate_limited`。

票据或秤屏候选须经显式确认。采用候选时在 `close`、`verify` 或 `amend-verify` 提供同单的 `document_id`、`candidate_id` 与对应确认数值。用于复称的皮重始终由独立量取确认。声学的 `audio_evidence` 单独记录实例 ID、照片 SHA-256、录音 SHA-256、质控与特征。

自动视觉适配器优先使用 `FRUIT_VISION_PYTHON`，未设置时自动发现仓库附带的 `vision_adapter.py`。不带候选选取参数的兼容接口使用登记参照目录。

本地适配器读取以下环境变量，并且只使用本地 safetensors：

```text
FRUIT_RTDETR_DIR=<含 config.json、preprocessor_config.json、*.safetensors 的目录>
FRUIT_SAM2_DIR=<含 config.json、preprocessor_config.json、*.safetensors 的目录>
FRUIT_VISION_DEVICE=cpu 或 cuda（可选，默认自动）
FRUIT_VISION_TORCH_THREADS=2（可选，限制 CPU 线程）
FRUIT_OCR_DET_DIR=<本地 PP-OCRv5 检测目录，可选>
FRUIT_OCR_REC_DIR=<本地 PP-OCRv5 识别目录，可选>
FRUIT_OCR_BACKEND=paddle_inference（可选移动权重的本地 CPU 后端）
FRUIT_OCR_ASCII_TEMP=<Windows 临时目录路径含非 ASCII 字符时，可设置为已有可写英文目录>
```

适配器调用 `from_pretrained(..., local_files_only=True)` 读取本地模型。当前照片的参照候选来自可见轮廓。使用者的实测参照在观察记录中标为 `user_measured_for_capture`。兼容的模板匹配流程读取 `references.json` 已登记的几何与尺寸。缺有效尺度时状态为 `need_reference`，零果、混合果类或质检失败时为 `need_retake`。

整单状态：`open`（待首拍）、`need_retake`（质检未过或零果，首图重拍不占补拍）、`need_reference`（缺有效参照，首图重拍不占补拍）、`blocked_model_missing` / `blocked_vision_error`（自动路径阻塞）、`awaiting_choice`（首图或补拍已形成草稿）、`locked`（已锁定结算）、`verified`（已独立去皮复称）、`stopped`。`draft` 包含逐果尺度、形状候选、体积、重量、重投影误差、整单区间和补拍建议；`locked` 后 `prediction_g`、`range_g`、`settlement` 冻结；`verified` 后 `truth_g` 为毛重减皮重，`error_g` 为绝对误差。

`templates.json` 当前为空，因此单模板与多模板状态为 `unavailable`。`densities.json` 保留三项文献参考常量及出处，默认 `calibrated=false`。仓库未附训练数据。

## 数据存放与网络范围

记录及照片保存在 `--data-dir` 下的 `fruit.sqlite3`。请在停止服务后备份整个数据目录。静态资源仅从同目录的 `web` 文件夹提供，不要把任何私有数据放入此目录。如需给手机演示，只在团队可信局域网使用 `--host 0.0.0.0` 并通过电脑局域网地址访问。服务没有用户账号，能访问它的人均能读取任务和照片。浏览器跨源写入会被拒绝。
## 智能分流与云端场景复核

创建订单时，`primary_shape` 可取 `smart`、`revolved` 或 `ellipsoid`。网页新单默认提交 `smart`，旧 API 调用省略该字段时仍采用 `revolved`。智能分流在质检及参照证据通过后逐果运行，结果中的 `routing` 记录规则版本、入选方法和建议来源。轮廓近圆且旋转体、椭球的估重相对差在 8% 以内时，采用两者等权均值。形状分流阈值是工程起点，误差范围沿用原有形状假设口径。

可在启动服务前设置下列环境变量。接口地址与模型调用名以所属端点的控制台为准。密钥只读自服务器的进程环境。未配置服务、超时、无法连接或返回无效建议时，保留本地分流。

| 环境变量 | 取值 |
| --- | --- |
| `FRUIT_SCENE_CLOUD_PROVIDER` | `modelarts`、`deepseek`。不设置时关闭远端建议。 |
| `FRUIT_SCENE_CLOUD_URL` | ModelArts 填控制台 HTTPS Chat Completions 地址或版本化基地址。DeepSeek 官网入口默认为 `https://api.deepseek.com`。 |
| `FRUIT_SCENE_CLOUD_MODEL` | 华为云图像理解填控制台对应的 `deepseek-v4.1-flash-1017`，DeepSeek 官网默认 `deepseek-flash`。 |
| `FRUIT_SCENE_CLOUD_API_KEY` | 对应服务端点的服务端密钥。 |
| `FRUIT_SCENE_CLOUD_TIMEOUT_S` | 默认 2.5 秒，最长 5 秒。 |
| `FRUIT_SCENE_CLOUD_VISION` | 默认关闭。设为 `1` 并选择受支持的模型时，网页显示逐单授权选项。只有在自动首图且请求 `cloud_scene_vision: true` 时，才允许发仅包含已分割果实的缩略图。 |

尺度核对依赖本地候选、实测或已核实规格。云端结果只在本地形状临界且有其他有效证据时辅助提示补拍，不能改变参照、密度、秤读数、果实数量或锁定重量。确认参照时复用这张照片已有的建议，不重复发图。云端设置及接口参见 [ModelArts 图像理解文档](https://support.huaweicloud.com/model-call-maas/model-call-011.html) 与 [DeepSeek Vision 文档](https://api-docs.deepseek.com/guides/vision/)。

### DeepSeek 参照对话

对当前待确认参照的照片，向 `POST /api/orders/{id}/reference-assist` 提交 `mode:"chat"`、`request_id`、`capture_token`、`message` 和 `cloud_consent:true`。可附当前选中的 `reference_id`。服务发送去背景的参照裁片、候选标线位置和最近对话。显式提交 `scene_consent:true` 时，未匹配到照片现有候选才发送遮住水果的缩略图定位。响应在当前观察记录的 `reference_assist.chat_turns` 中保存问答。

定位到的候选须通过本地轮廓和标线核对才加入 `reference_options`。只得到位置时，`preview_region` 用于预览虚线框。用户对同一条已选标线直接输入如「14 厘米」时，界面可预填长度。正式尺度仍由 `/reference` 接收并校验。

### DeepSeek 双模型估重

现场首图通过自动识别和质检，并确认同图量测边的实测长度或可核验规格后，`/mass-route` 根据果类、轮廓、遮挡及已安装权重得到候选。双模型适用于匹配模型条件的无遮挡单颗苹果，组合中至少一套模型使用实际尺度。甜橙、侧视融合和多果订单按各自可用的定标几何流程处理。

DeepSeek 对每次的新图证据选择两个不同的候选。请求仅含摘要指标和模型卡，使用 Chat Completions 的 JSON 输出。模型在本机运行，`models` 记录各自的预测克重与版本，`prediction_g` 是两项克重的算术平均值，`gap_g` 是两者的绝对差。任何一个模型运行失败时均值为空。云端超时或返回不合法的组合时，`source` 标为 `local`，使用基于已有称重验证的本地排序。相同首图及标定证据的成功结果复用，换图或补拍后重新计算。

对有确认参照的近圆苹果，选模请求同时附当次适用组合在 ECUSTFD 开发组的实称 MAE 与样本数。DeepSeek 仍可从符合当前输入要求的模型中选择。选模策略版本随结果保存，更新策略后可重算未锁定订单。候选及历史对照摘要见 `mass_router.py`。此包未附实验数据。

官网默认使用进程中的 `DEEPSEEK_API_KEY`。ModelArts 可用上表的 `FRUIT_SCENE_CLOUD_*` 显式配置。双模型选模默认等待 10 秒，可设 `FRUIT_MASS_CLOUD_TIMEOUT_S`，最长 15 秒。可选估重权重默认在项目内的 `models/extra`，也可用 `FRUIT_MASS_MODELS_ROOT` 指定该目录。没有两套可运行且兼容的权重时，现有几何估重仍可使用。[DeepSeek JSON 输出](https://api-docs.deepseek.com/guides/json_mode/)

按当前策略生成且含 `reference_confirmed:true` 的 `estimated` 结果可把 `mass_route.token` 作为 `mass_route_token` 提交给 `/close`。锁定证据存入 `locked_evidence.mass_route`，`range_g` 为空。独立复称后才计算融合估重误差，模型差值用于查看预测分歧。
