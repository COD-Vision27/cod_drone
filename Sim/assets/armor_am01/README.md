# armor_am01 小装甲仿真资产

由官方 AM01 装甲模块 STEP 转换得到，用于 B/C 任务的装甲板目标/保护对象。

## 文件

| 文件 | 说明 |
| --- | --- |
| `armor_am01.usdc` | 可视网格 + 正面板 + 双灯条 + 编号贴花 + 静态碰撞 |
| `meshes/armor_am01.stl` | 官方几何，米制，正面 +X，原点在面中心 |
| `textures/digit_1..5.png` | 1–5 编号贴图 |
| `Sim/config/assets/armor_am01.yaml` | 资产配置与尺寸 |

## 几何

- 名义外形 140 × 125 mm；命中矩形 135 × 125 mm；碰撞厚度 19 mm。
- 灯条：长 56 mm，中心距 131.6 mm，红/蓝可选。
- 坐标：**+X 为面板外法向，+Y 为宽度，+Z 为高度**；原点在命中面中心。
- 官方网格前表面在 `x ≈ -2.1 mm`；正面板、灯条、编号贴花依次在 `-2.1..0 mm`，碰撞体前表面在 `x = 0`。
- 官方 STEP 的正面为 CAD **−Z**；转换时做了旋转和面中心平移。

## 变体

USD 根部有两个 variant set：

| Variant set | 可选值 | 作用 |
| --- | --- | --- |
| `team` | `red` / `blue` | 左右灯条发光颜色 |
| `digit` | `1`–`5` | 中央编号贴图 |

默认 `team=red`、`digit=1`。场景生成器应按任务配置设置目标板/干扰板的编号与颜色。

## 碰撞

`Collision` 是静态 `UsdPhysics.CollisionAPI` 立方体（135 × 125 × 19 mm），`purpose=proxy`，不参与渲染；没有 RigidBody，因此是固定靶。

## 构建

```bash
# 1) 官方 STEP -> STL（需要 OpenCASCADE/OCP，Python 3.10 环境）
python scripts/build/convert_step_to_stl.py --step AM01-STEP.STEP --out /tmp/am01.stl
# 2) STL -> USD（airplan_SIM 环境）
conda activate airplan_SIM
cd Sim
python scripts/build/build_armor_usd.py --model am01 --source-stl /tmp/am01.stl
```

官方 STEP 下载：
`https://rm-static.djicdn.com/tem/RoboMaster裁判系统装甲模块AM01-STEP.STEP`

## 注意

- 灯条、面板和编号贴花是按官方外形重建的简化视觉件，不替代实物外观验收。
- 编号贴图是仿真识别用的唯一标记；实物需使用对应贴纸/印刷图案。
- 若场景需要把装甲板装到支架上，支架不在本资产内，由场景资产单独提供。
