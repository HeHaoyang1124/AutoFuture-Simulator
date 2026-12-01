# Filament → bgfx 迁移评估与计划

> 评估日期：2026-12-29
> 状态：**仅评估，未改代码**（Filament 版本已备份）

---

## 1. 结论（TL;DR）

**能，而且可以做到「真实性不输 Filament、甚至更精致」。**

核心判断依据：

- 当前 Filament 渲染管线本质是一套**标准真实感管线**：glTF 风格 PBR（Cook-Torrance）＋ IBL 环境光照 ＋ 程序化天空盒 ＋ 方向光 CSM 软阴影 ＋ GTAO ＋ 体积雾 ＋ Bloom ＋ ACES 色调映射 ＋ FXAA/MSAA。
- 这些**每一项在 bgfx 都有成熟实现或可直接移植的开源实现**：bgfx 官方 examples 自带 `ibl`、`shadowmaps`（CSM+PCF）、`assao`（Intel 自适应屏幕空间 AO，质量与 GTAO 同级甚至更优）、`hdr`/`bloom`（色调映射＋辉光）。
- 唯一没有开箱即用的只有 **LISPSM 阴影优化** 和 **体积雾**，需要自行实现或降级，但对本仿真场景影响有限。

**换 bgfx 最大的额外收益不是画质，而是架构收益**：bgfx 是纯 C++（`bx`/`bimg`/`bgfx`）库，可用 GCC/libstdc++ 编译，能**彻底消除当前 Filament 的 libc++ ABI 隔离问题**（现在必须用 clang++ 单独编译一个服务进程 + staged glibc runtime）。详见第 5 节。

---

## 2. 当前 Filament 渲染管线特性盘点

依据 `src/camera/filament_renderer.cpp` 逐条梳理：

| #  | 特性            | 当前实现与参数                                                                                              | 与渲染引擎的耦合度          |
|----|---------------|------------------------------------------------------------------------------------------------------|--------------------|
| 1  | 地面 PBR 材质     | 沥青 albedo（sRGB8_A8，A=roughness）＋ normal（RGBA8，A=AO），macro 细节二次采样 `uv*0.137`、wear `uv*0.071`          | 材质 shader（filamat） |
| 2  | 锥桶塑料材质        | 纯色 baseColor ＋ roughness ＋ reflectance（来自 GLB）                                                       | 材质 shader（filamat） |
| 3  | 反光带材质         | 纯色 ＋ roughness ＋ reflectance ＋ emissive（来自 GLB）                                                      | 材质 shader（filamat） |
| 4  | 程序化沥青纹理       | `makeAsphaltMaps` 1024²，fbm/value noise，手写 mipmap                                                    | **引擎无关（CPU）**      |
| 5  | 程序化天空 cubemap | `skyRadiance` 512，RGBA16F，Hillaire 2020 大气散射（Rayleigh/Mie 单次散射＋多重散射近似＋日落暖色＋太阳圆盘 limb darkening＋高层薄云） | **引擎无关（CPU）**      |
| 6  | IBL           | `IndirectLight`（reflections＋irradiance），intensity 800；`Skybox` intensity 1.0                         | 引擎内置               |
| 7  | 太阳方向光         | SUN，100000 lux，方向 `(0.62,0.38,0.58)`，sun angular radius 0.53°                                        | 引擎内置               |
| 8  | 阴影            | 4 级 CSM（LISPSM），PCF 软阴影，penumbra scale 1.0                                                           | 引擎内置               |
| 9  | 环境光遮蔽         | GTAO，radius 0.42，power 1.25，high quality                                                             | 引擎内置               |
| 10 | 体积雾           | fog distance 28，cutOff 340，maxOpacity 0.90，heightFalloff 0.008，inScattering，fogColorFromIbl          | 引擎内置               |
| 11 | Bloom         | threshold highlight 700，strength 0.045                                                               | 引擎内置               |
| 12 | 色调映射          | ACES，saturation 1.02，contrast 1.02                                                                   | 引擎内置               |
| 13 | 抗锯齿           | MSAA 4x custom resolve ＋ FXAA                                                                        | 引擎内置               |
| 14 | 相机            | 水平 FOV 90°，exposure f/10、1/125s、ISO50，正交化 frame                                                      | 引擎内置               |
| 15 | 离屏渲染          | Vulkan headless swapchain，readPixels RGBA→RGB                                                        | 引擎内置               |
| 16 | 锥桶 GLB 加载     | `cone_glb_loader` 运行时解析                                                                              | **引擎无关（纯 C++）**    |

**关键洞察**：第 4、5、16 项（约 400 行代码，占渲染器总逻辑很大比重）是**纯 CPU 计算，与渲染引擎完全无关**，迁移时 100% 原样复用。真正需要重写的是引擎 API 调用、3 个材质 shader、IBL 生成和后处理链组织。

---

## 3. 可行性评估：能否达到渲染效果等效？

### 3.1 逐项等效性判断

| Filament 特性 | bgfx 对应方案 | 等效度 | 说明 |
|---|---|---|---|
| PBR 材质（Cook-Torrance 金属粗糙度工作流） | 手写 GLSL（bgfx `examples/18-ibl` 有现成参考） | ✅ 完全等效 | 同一套 BRDF 公式，材质参数直接经 uniform 传入 |
| 地面 albedo/normal 纹理＋mipmap | `bgfx::createTexture2D` ＋ sampler | ✅ 完全等效 | 纹理格式/采样等价 |
| 程序化沥青/天空生成 | **原样复用现有 C++ 代码** | ✅ 完全等效 | 纯 CPU，与引擎无关 |
| IBL（irradiance ＋ 预滤波 specular ＋ BRDF LUT） | 自行生成：CPU 卷积 或 compute shader 或 `cmft` 工具（bgfx 作者出品） | ✅ 完全等效 | 见 §3.2 |
| Skybox | 手写 skybox shader（cubemap 采样） | ✅ 完全等效 | 简单 |
| 方向光 | uniform 传入方向/颜色 | ✅ 完全等效 | 简单 |
| CSM 阴影（4 级） | `examples/16-shadowmaps`（CSM＋PCF） | ⚠️ 等效（无 LISPSM） | LISPSM 需自行实现或降级 |
| PCF 软阴影 ＋ sun angular radius | PCF 可等效；angular radius 需多 tap 卷积 | ⚠️ 部分等效 | 可自行增强 |
| GTAO | `examples/39-assao`（Intel ASSAO） | ✅ 等效甚至更优 | ASSAO 与 GTAO 同为顶级 SSAO |
| Bloom | `examples/38-bloom`（bright＋blur＋composite） | ✅ 完全等效 | 手动组织 pass |
| ACES 色调映射＋色彩分级 | 手写 shader（标准 Narkowicz ACES ＋ sat/contrast） | ✅ 完全等效 | 公式公开 |
| FXAA ＋ MSAA 4x | FXAA 手写（公开实现）＋ bgfx MSAA render target | ✅ 完全等效 | — |
| 体积雾（in-scattering） | 深度重建＋指数雾（简单）或 raymarch 体积雾（完整） | ⚠️ 部分等效 | 见 §3.3 |
| 相机 | 直接构造 proj/view 矩阵 ＋ exposure uniform | ✅ 完全等效 | — |
| 离屏渲染＋readback | offscreen render target ＋ `bgfx::readTexture` | ✅ 完全等效 | — |

### 3.2 IBL 预滤波是本项目迁移的关键工作点

当前 Filament 用一行 `IndirectLight::Builder().reflections(skyCube)` 自动完成 irradiance＋specular 预滤波。bgfx 下需自行生成三个资源：

1. **irradiance cubemap**（漫反射，低分辨率 32² 即可）—— CPU 余弦卷积或 compute shader；
2. **prefiltered specular cubemap**（GGX 采样卷积，多 mip 对应不同 roughness）—— CPU 采样卷积或 `cmft` 或 compute shader；
3. **BRDF LUT**（2D 查找表，DFG 项）—— 标准生成，可离线烘焙为常量。

对本项目，**天空 cubemap 是程序生成且静态的**（太阳方向固定、一天不变），因此 IBL 全部可以**在启动时 CPU 生成一次**，不需要 compute shader 依赖，实现简单可靠。

### 3.3 体积雾的取舍

Filament 的体积雾含 in-scattering（太阳光在雾中散射）＋ height falloff ＋ fogColorFromIbl。bgfx 无内置，两个选项：

- **方案甲（推荐先做）**：后处理深度重建＋指数雾，颜色取屏幕上方天空色近似。对本仿真（晴天、雾浓度 density 0.004 很轻）视觉差异极小；
- **方案乙（可选增强）**：单次 raymarch 体积雾（屏幕空间），可精确复现 in-scattering，成本约 1-2ms。

### 3.4 「更精致」的空间

bgfx 的 shader 完全可控，不受 Filament 材质编译器封装限制，可选增强点：
- 大气散射换双次散射（Hillaire 2020 完整版）；
- AO 用 ASSAO（当前 GTAO 在 llvmpipe 下已开 high，ASSAO 自适应性更好）；
- 阴影增强 PCF 多 tap 软阴影／VSM。

---

## 4. 架构决策（关键）

| 方案 | 说明 | 优点 | 缺点 | 适用 |
|---|---|---|---|---|
| **A. 等价替换（保守）** | 保持现有进程隔离架构：C ABI（`filament_renderer.h`）不变、clang++ 服务进程不变，只把内部渲染后端换成 bgfx | 改动最小、风险最低；camera_node/协议/launch 全不动 | 仍保留 ABI 隔离复杂度 | **首推** |
| **B. 彻底整合（激进）** | bgfx 用 GCC 编译，直接静态链接进 camera_node，删除独立服务进程＋staged glibc | 消除 ABI 隔离，架构最简，省一个进程通信 | 改动大，需重构 camera_node 渲染集成 | 方案 A 验证后可选 |

**推荐路线**：先做方案 A（等价替换，逐阶段可回归），渲染效果验证等效后，再评估是否做方案 B。两者共用同一套 bgfx 渲染层代码，方案 A 的成果可直接被方案 B 复用。

---

## 5. 分阶段迁移计划

### 阶段 0 — bgfx 依赖引入与最小骨架（1–2 天）
- vendor `bgfx`/`bx`/`bimg`（源码或子模块），集成 `shaderc` 工具链（GLSL→平台二进制）。
- 后端沿用 **Vulkan**（与当前一致，验证 llvmpipe 软件渲染可用）。
- 搭最小 headless 骨架：offscreen render target（RGBA16F）＋ 清屏 ＋ readback 一张纯色图，走通「编译→运行→读回」闭环。

### 阶段 1 — 几何与资源上传（1–2 天）
- **复用** `cone_glb_loader`（GLB 解析，引擎无关）。
- 顶点/索引 buffer 上传：bgfx vertex layout 与现有 `PackedVertex`（pos + tangent 四元数 + uv）对齐。
- **复用** `makeAsphaltMaps` → `bgfx::createTexture2D`（含 mipmap）。
- **复用** `skyRadiance` → `bgfx::createTextureCube`（RGBA16F）。
- 地面平面几何上传。

### 阶段 2 — 材质与着色（2–3 天）
- 手写 3 个 GLSL PBR shader（ground/cone/band），逐行对齐当前 filamat 材质逻辑：
  - ground：albedo × macroGain × wear、roughness、AO、normal 解包；
  - cone：纯色 baseColor/roughness/reflectance；
  - band：纯色＋emissive。
- uniform 传递全部材质参数（与当前 `setParameter` 一一对应）。
- tangent 四元数在 shader 里解包为 TBN（与 Filament `packTangentFrame` 约定一致）。

### 阶段 3 — 光照、IBL 与阴影（3–5 天）
- 太阳方向光 uniform（方向/颜色/intensity 与当前 SUN 对齐）。
- IBL：启动时 CPU 生成 irradiance ＋ prefiltered specular ＋ BRDF LUT（§3.2）。
- Skybox shader。
- 4 级 CSM ＋ PCF 软阴影（参考 `examples/16-shadowmaps`）。
- （可选）sun angular radius 软阴影、LISPSM。

### 阶段 4 — 后处理链（3–5 天）
- 离屏 HDR render target（RGBA16F）→ 各 pass 依次：
  - AO pass（ASSAO，参考 `examples/39-assao`）；
  - Bloom（bright＋多级 blur＋composite，参考 `examples/38-bloom`）；
  - 雾 pass（深度重建＋指数雾，方案甲）；
  - ACES 色调映射＋saturation/contrast（颜色分级）；
  - FXAA ＋ MSAA resolve。

### 阶段 5 — 相机与 readback（1 天）
- proj/view 矩阵构造（水平 FOV、exposure 换算为 tone map 前缩放系数，对齐 f/10、1/125s、ISO50）。
- offscreen readback（RGBA16F→RGB8，注意与当前 sRGB 输出一致）。

### 阶段 6 — 接口封装与回归（1–2 天）
- 保留 `filament_renderer.h` 的 C ABI（函数签名不变，`assets_dir` 参数沿用），内部实现整体替换。
- 编译脚本适配（方案 A 仍走 clang++ 隔离；方案 B 改 GCC）。
- **回归验证**：锥桶 map 更新＋多视角渲染，与 Filament 备份版并排比对（结构相似性，非像素级），确认地面/锥桶/反光带/天空/阴影/雾/曝光一致性。

---

## 6. 工作量与风险

**工作量估算**（单人全职）：
- 阶段 0–2（骨架＋资源＋材质）：约 1 周
- 阶段 3–4（光照/IBL/阴影/后处理）：约 1–1.5 周
- 阶段 5–6（相机/封装/回归）：约 0.5 周
- **总计约 2.5–3 周**，加调试与质量调优缓冲约 **3–4 周**。

**主要风险**：

1. **无材质编译器**：Filament 的 filamat 会自动处理大量 PBR 样板代码；bgfx 全手写 shader，需要较扎实的渲染工程经验。**缓解**：bgfx `ibl`/`pbr` example 提供成熟 BRDF 参考，逐项对齐。
2. **IBL/CSM/AO/雾为引擎级特性**：需自行正确实现才能达到 Filament 质量。**缓解**：官方 example 提供 ASSAO/CSM/IBL 参考，雾用方案甲先降级。
3. **shaderc 工具链集成**：需在构建流程接入 GLSL 编译。**缓解**：shaderc 是 bgfx 官方工具，Vulkan 后端编译链路成熟。
4. **色调/曝光一致性**：ACES 与曝光换算需精确对齐，否则整体亮度/色彩有偏差。**缓解**：ACES 为公开公式，曝光系数可直接从光圈/快门/ISO 计算，阶段 6 专项回归。

---

## 7. 建议

1. **先做方案 A（等价替换）**，逐阶段提交、每阶段可运行回归，避免一次性大改难定位。
2. **阶段 3 的 IBL 用 CPU 启动时生成**（天空静态，无需 compute shader），降低复杂度。
3. **体积雾先降级为指数雾**（方案甲），视觉验证后再决定是否上 raymarch。
4. 渲染效果验收以**结构相似性 + 关键要素（锥桶颜色/反光带高光/阴影方向/天空色调/曝光）**为准，不追求像素级一致。