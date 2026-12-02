1. 数据集简介
模拟电路的版图后寄生参数会影响电路的直流工作点、频率响应、稳定性和瞬态行为。ParasGB2.0 将模拟电路的网表拓扑与版图后寄生信息组织为图数据，为基于图神经网络（GNN）的寄生参数预测及后续电路级验证提供数据基础。

数据集采用统一的图构建思路：
1. 从前端网表中提取器件、引脚、网络和端口之间的基础连接关系；
2. 对模拟电路进行版图后寄生参数提取，资料中使用 Magic RC；
3. 将寄生参数标签关联到基础图结构，并通过相应的标签/虚拟边表达候选寄生关系；
4. 形成可用于图学习的异构图样本。
模拟电路数据统一基于 SkyWater 130 nm 工艺。
1.1 数据集规模
模拟电路数据集共包含 891 个 Graph 样本，分为以下五个电路族：
电路族	数据集标识	Graph 数量	平均节点数/图	Device/图	Pin/图	Net/图	Port/图
Ahuja OTA	ahuja_ota	147	91	15	58	13	5
五管 OTA	five_transistors_ota	139	39	5	20	8	6
Miller OTA	miller_ota	151	66	11	40	10	5
Feed-Forward Amplifier	ota_ff	232	79	13	52	10	4
OTA-LPF	ota_lpf	222	75	13	44	11	7
Overall	—	891	71.54	11.74	43.97	10.43	5.39


注：上表中的节点类别数量为每个 Graph 的平均规模统计；Overall 为按 Graph 数量加权后的平均值。PDF 原图中 Port 列靠近页面右边缘，部分数值显示不完整；表中各电路族的 Port 数量可由 Nodes - Device - Pin - Net 得到（例如 Ahuja OTA：91 - 15 - 58 - 13 = 5），Overall 的 Port 平均值为按 Graph 数量加权后的 5.39。
1.2 电路类型
电路族	电路结构与典型用途
Miller OTA (miller_ota)	多级电压放大结构，可用于运算放大器、误差放大器和高增益模拟前端。
Ahuja OTA (ahuja_ota)	采用高频补偿的多级放大结构，面向高速运算放大器和高带宽模拟前端。
Feed-Forward Amplifier (ota_ff)	通过前馈路径改善频率响应，适用于高速或宽带放大器。
5-Transistor OTA (five_transistors_ota)	结构较简单的跨导放大单元，可用于 OTA、模拟计算、滤波器和基本增益单元。
OTA-LPF (ota_lpf)	低通滤波结构，可用于去噪、信号调理和 ADC 前端。


2. 异构图数据结构
2.1 节点类型
模拟电路图包含四类节点：
- Device： 电路中的器件节点，例如 MOS 管、电容和电阻；
- Pin： 器件引脚节点；
- Net： 连接多个器件引脚的网络节点；
- Port： 电路输入、输出或其他外部端口节点。
因此，Analog 图中确实包含 Device、Pin、Net、Port 四类节点。Net 和 Port 不仅出现在拓扑关系定义中，也出现在 PDF 第 2 页的图规模统计表中。
2.2 拓扑边
基础拓扑关系由前端网表构建，包含以下有向关系：
边类型	含义
(device, has_pin, pin)	器件包含引脚
(pin, belongs_to, device)	引脚属于器件
(pin, connects, net)	引脚连接到网络
(net, connected_by, pin)	网络由引脚连接
(port, connects, net)	端口连接到网络
(net, has_port, port)	网络关联端口


通过这些关系，图结构能够表达器件—引脚—网络—端口之间的连接拓扑。
2.3 寄生参数关系与虚拟边
模拟电路数据说明中列出的虚拟边为：
虚拟边	对应物理关系
(net, cap_candidate, net)	两个网络之间的耦合电容候选关系，对应 Cc


模拟电路部分明确说明：该图结构没有构建 Pin-Pin 虚拟边。

关于 Reff 的说明： ParasGB2.0 的模拟电路 Baseline 和后仿实验均包含 Reff（等效电阻）预测或重建任务；但数据集结构说明中没有进一步明确给出 Reff 在模拟图中的候选边存储方式。因此，本 README 不对其具体边类型作额外假设。实际使用时应以数据文件和对应的数据加载代码为准。
3. 节点特征
3.1 Device 节点特征
资料中给出的 Device 节点包含 8 维特征：
特征索引	特征名称	含义
0	is_nmos	是否为 NMOS 器件
1	is_pmos	是否为 PMOS 器件
2	is_cap	是否为电容器件
3	w	器件宽度
4	l	器件长度
5	nf	器件指数量
6	is_res	是否为电阻器件
7	resistance_ohm	电阻值（Ω）；非电阻器件按数据定义处理


其中，器件类型标识用于区分不同器件类别，w、l 和 nf 描述器件尺寸与结构信息。
3.2 Pin 节点特征
资料中给出的 Pin 节点特征用于描述引脚在器件中的端点角色：
特征索引	特征名称	含义
0	is_D	是否为 MOS 漏极引脚
1	is_G	是否为 MOS 栅极引脚
2	is_S	是否为 MOS 源极引脚
3	is_B	是否为 MOS 衬底引脚
4	is_cap_p	是否连接电容正极
5	is_cap_n	是否连接电容负极


3.3 Net 与 Port 节点特征说明
Net 和 Port 均属于 Analog 异构图的节点类型，并参与图拓扑连接：
- Net 通过 (pin, connects, net) / (net, connected_by, pin) 与 Pin 建立连接；
- Port 通过 (port, connects, net) / (net, has_port, port) 与 Net 建立连接。
需要区分节点类型和节点特征定义：PDF 的 Analog 节点特征表明确展开了 Device 和 Pin 的特征字段，但没有单独列出 Net、Port 的 Analog 特征维度及字段名称。PDF 第 3 页出现的 Net、Port 特征字段属于 Digital 数据集，不能直接移植为 Analog 特征。Net、Port 的实际特征应以数据包中的图对象和数据加载代码为准。
4. 寄生参数预测标签
ParasGB2.0 的模拟电路实验围绕三类寄生参数开展预测与电路级验证。
标签	英文名称	含义	主要物理作用
Cg	Ground Capacitance	对地电容	描述网络对地的寄生电容负载
Cc	Coupling Capacitance	耦合电容	描述不同网络之间的寄生电容耦合
Reff	Effective Resistance	等效电阻	描述互连电阻的等效影响


4.1 标签统计字段
数据说明中给出了以下四种标签统计特征：
字段	含义
mean_F	所有 Layout 后端寄生网表中的平均值
var_F2	所有 Layout 后端寄生网表中的方差
max_F	所有 Layout 后端寄生网表中的最大值
min_F	所有 Layout 后端寄生网表中的最小值

