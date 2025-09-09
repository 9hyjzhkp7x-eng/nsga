from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem
from pymoo.optimize import minimize
from tqdm import tqdm

initial_prestress_forces ='初始索力.csv'
lb = np.array(initial_prestress_forces) * 0.5
ub = np.array(initial_prestress_forces) * 1.5 # 调整上界

# 计算惩罚项
def calculate_stress_with_sag_effect(node_i, node_j, disp_i, disp_j, L0, E, A, T):
    xi, yi = node_coords[node_i]
    xj, yj = node_coords[node_j]

    # 索两端节点的当前坐标
    # 索两端节点的当前坐标（位移从mm转换为m）
    x_i = xi + disp_i[0] / 1000  # 将位移从mm转为m
    y_i = yi + disp_i[1] / 1000  # 将位移从mm转为m
    x_j = xj + disp_j[0] / 1000  # 将位移从mm转为m
    y_j = yj + disp_j[1] / 1000  # 将位移从mm转为m

    # 计算水平和垂直方向的变化量
    delta_L = np.sqrt((x_j - x_i) ** 2 + (y_j - y_i) ** 2) - L0

    # 计算索应力
    sigma = T / A

    # 计算垂度
    r = (gamma * L0 ** 2) / (8 * sigma)

    # 计算有效弹性模量 Eeq
    Eeq = E / (((1 + ((gamma * L0) ** 2 * E)) / (12 * (T/A) ** 3)))

    # 计算应力
    stress = Eeq * delta_L / L0

    return stress

def calculate_length(node_i, node_j):
    xi, yi = node_coords[node_i]
    xj, yj = node_coords[node_j]
    return np.sqrt((xj - xi) ** 2 + (yj - yi) ** 2)

class BeamOptimizationProblem(Problem):
    def __init__(self, model, data_list, lb, ub, scaler_y_dis, scaler_y_in):
        super().__init__(n_var=len(lb), n_obj=2, n_constr=0, xl=lb, xu=ub)
        self.model = model
        self.data_list = data_list
        self.scaler_y_dis = scaler_y_dis
        self.scaler_y_in = scaler_y_in

    def _evaluate(self, x, out, *args, **kwargs):
        f1 = []
        f2 = []
        f3 = []
        g1 = []  # 约束1：位移
        g2 = []  # 约束2：应力

        for tensions in x:
            data = prepare_data(tensions, scaler_x_mean, scaler_x_std, scaler_edge_mean,
                                scaler_edge_std)
            if data is None:
                print(f"prepare_data returned None for tensions: {tensions}")
                f1.append(float('inf'))
                f2.append(float('inf'))
                f3.append(float('inf'))
                continue
            try:
                with torch.no_grad():
                    data = data.to(device)
                    dis_output, in_output = self.model(data)
                    predicted_displacements = dis_output.cpu().numpy().reshape(-1, 2)
                    My = in_output.cpu().numpy().reshape(-1, 2)
                    in_output_beam = My[:10]  # 前 10 个元素对应主梁单元
                    in_output_tower = My[10:15]  # 接下来的 5 个元素对应主塔单元

                    # 反标准化
                    predicted_displacements = self.scaler_y_dis.inverse_transform(predicted_displacements)
                    My_I_J_inverse = self.scaler_y_in.inverse_transform(in_output_beam)
                    TOWER_My_I_J_inverse = self.scaler_y_in.inverse_transform(in_output_tower)


                    # 计算主塔的长度
                    tower_node_indices = [12, 13, 14, 15, 16]  # 主塔节点的索引
                    tower_length = sum(calculate_length(tower_node_indices[i], tower_node_indices[i + 1]) for i in range(len(tower_node_indices) - 1))

                # 计算目标1：总位移绝对值的均值
                predicted_displacement_y = predicted_displacements[:11, 1]

                # 计算目标2：梁弯矩能量
                My_I = My_I_J_inverse[:, 0]
                My_J = My_I_J_inverse[:, 1]
                moment_energy_1 = 0.5 * ((My_I ** 2 / (E1 * Iy1)) + (My_J ** 2 / (E1 * Iy1))) * length1
                total_moment_energy = np.mean(moment_energy_1)

                # 计算目标2：塔弯矩能量
                TOWER_My_I = TOWER_My_I_J_inverse[:, 0]
                TOWER_My_J = TOWER_My_I_J_inverse[:, 1]
                tower_node_pairs = [(12, 6), (6, 13), (13, 14), (14, 15), (15, 16)]

                # 节点坐标字典
                tower_coordinates = {
                    12: [100, -15],
                    6: [100, 0],  # 假设你有节点6的坐标，请确认
                    13: [100, 40],
                    14: [100, 45],
                    15: [100, 50],
                    16: [100, 55]
                }

                def calculate_length1(node1, node2):
                    x1, y1 = node1
                    x2, y2 = node2
                    return np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

                # 计算主塔单元的长度
                tower_length = []
                for node_i, node_j in tower_node_pairs:
                    length = calculate_length1(tower_coordinates[node_i], tower_coordinates[node_j])
                    tower_length.append(length)

                if len(TOWER_My_I) != len(tower_length) + 1:
                    TOWER_My_I = TOWER_My_I[:len(tower_length) + 1]
                    TOWER_My_J = TOWER_My_J[:len(tower_length) + 1]
                tower_moment_energy = 0.5 * (
                            (TOWER_My_I ** 2 / (E2 * Iy2)) + (TOWER_My_J ** 2 / (E2 * Iy2))) * tower_length
                tower_moment_energy = np.mean(tower_moment_energy)

                total_displacement_abs_sum = np.mean(np.abs(predicted_displacement_y))
                total_moment_energy = np.mean([total_moment_energy, tower_moment_energy])

                # 计算约束1：位移不能超过限制
                max_displacement = np.max(np.abs(predicted_displacement_y))
                displacement_constraint = max_displacement - displacement_limit
                g1.append(displacement_constraint)

                # 计算约束2：应力不能超过限制
                max_stress = 0
                for ele in cable_elements:
                    node_i, node_j = ele[1], ele[2]
                    L0 = calculate_length(node_i, node_j)
                    disp_i = predicted_displacements[node_i - 1]
                    disp_j = predicted_displacements[node_j - 1]
                    A_cable = ele[3]  # 使用索的截面面积
                    T = tensions[ele[0] - 16]  # 初始拉力
                    stress = calculate_stress_with_sag_effect(node_i, node_j, disp_i, disp_j, L0, E_cable, A_cable, T)
                    max_stress = max(max_stress, abs(stress))

                stress_constraint = max_stress - stress_limit
                g2.append(stress_constraint)
                # 计算惩罚项
                C_delta = 0
                C_sigma = 0

                for disp in predicted_displacement_y:
                    if abs(disp) > displacement_limit:
                        C_delta += abs(disp - displacement_limit) / displacement_limit

                # 添加应力约束条件
                for ele in cable_elements:
                    node_i, node_j = ele[1], ele[2]
                    L0 = calculate_length(node_i, node_j)
                    disp_i = predicted_displacements[node_i - 1]
                    disp_j = predicted_displacements[node_j - 1]
                    A_cable = ele[3]  # 使用索的截面面积
                    T = tensions[ele[0] - 16]  # 初始拉力
                    stress = calculate_stress_with_sag_effect(node_i, node_j, disp_i, disp_j, L0, E_cable, A_cable, T)
                    if abs(stress) > stress_limit:
                        C_sigma += abs(stress - stress_limit) / stress_limit

                C = C_delta + C_sigma
                B = 1
                epsilon = 1
                qp = (1 + C) ** epsilon

                total_displacement_abs_sum1 = (1 + C_delta) * B * total_displacement_abs_sum
                total_moment_energy1 = (1 + C_sigma) * B * total_moment_energy
                tension_std = np.std(tensions)

                f1.append(total_displacement_abs_sum1)
                f2.append(total_moment_energy1)

            except Exception as e:
                print(f"An error occurred during evaluation: {e}")
                f1.append(float('inf'))
                f2.append(float('inf'))
                f3.append(float('inf'))

            out["F"] = np.column_stack([f1, f2])

# 创建问题实例
problem = BeamOptimizationProblem(model, data_list, lb, ub, scaler_y_dis, scaler_y_in)
import numpy as np
import random
# 设置随机数种子
seed = 42
np.random.seed(seed)
random.seed(seed)

# 定义 NSGA-II 算法
algorithm = NSGA2(
    pop_size=100,
    n_offsprings=100,
    crossover_prob=0.9,  # 控制交叉概率
    mutation_prob=0.1,  # 控制变异概率
    eliminate_duplicates=True
    )

# 定义迭代代数
max_generations = 500

# 设置进度条
pbar = tqdm(total=max_generations, desc="NSGA-II Generations", unit="gen")

# 存储每一代的目标函数值
all_objective_values = []

# 记录优化过程的开始时间
optimization_start_time = time.time()

# 运行优化过程
res = minimize(problem,
               algorithm,
               ('n_gen', max_generations),
               seed=100,
               verbose=True,
               callback=lambda algorithm: (pbar.update(1), all_objective_values.append(algorithm.pop.get("F"))))

# 记录优化过程的结束时间
optimization_end_time = time.time()
print(f"使用GNN模型优化过程时间: {optimization_end_time - optimization_start_time:.2f} 秒")

# 关闭进度条
pbar.close()
