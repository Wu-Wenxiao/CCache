import pandas as pd
import numpy as np
import json

def generate_stepwise_q_hat(csv_path, output_json="stepwise_q_hat.json", confidence_level=0.95):
    """
    读取校准 CSV，按步数 (step) 和流类型 (flow_type) 计算 CP 置信上界。
    缺失的步数自动填充为 0.0。
    新增: 输出一个按步数严格排序的全局 all_list。
    """
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # 计算 alpha
    alpha = 1.0 - confidence_level
    
    # 拆分条件流和无条件流
    df_cond = df[df['flow_type'] == 'even_cond']
    df_uncond = df[df['flow_type'] == 'odd_uncond']
    
    # 获取最大步数
    max_step = df['step'].max()
    if pd.isna(max_step):
        print("CSV is empty!")
        return [] # 【修改】防御性返回空列表
    max_step = int(max_step)
    
    # 辅助函数：严格按照 CP 公式计算分位数
    def calculate_cp_quantile(scores, alpha):
        n = len(scores)
        if n == 0:
            return 0.0  # 缺失步数暂时性设置为 0
        q_level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
        return float(np.quantile(scores, q_level, method='higher'))

    q_hat_cond = {}
    q_hat_uncond = {}

    print(f"Calculating {confidence_level*100:.0f}% quantiles for steps 0 to {max_step}...")

    # 1. 遍历所有可能的条件流步数 (偶数步: 0, 2, 4...)
    for step in range(0, max_step + 1, 2):
        scores = df_cond[df_cond['step'] == step]['cp_score'].values
        q_hat = calculate_cp_quantile(scores, alpha)
        q_hat_cond[str(step)] = q_hat

    # 2. 遍历所有可能的无条件流步数 (奇数步: 1, 3, 5...)
    for step in range(1, max_step + 1, 2):
        scores = df_uncond[df_uncond['step'] == step]['cp_score'].values
        q_hat = calculate_cp_quantile(scores, alpha)
        q_hat_uncond[str(step)] = q_hat

    # 3. [新增] 缝合成按顺序排列的全局列表 (all_list)
    all_list = []
    for step in range(max_step + 1):
        if step % 2 == 0:
            all_list.append(q_hat_cond.get(str(step), 0.0))
        else:
            all_list.append(q_hat_uncond.get(str(step), 0.0))

    # 4. 组合结果
    result = {
        "cond": q_hat_cond,
        "uncond": q_hat_uncond,
        "all_list": all_list  # <--- 新增的键值
    }

    # 5. 导出为 JSON 供推理时查表使用
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=4)
        
    print(f"Successfully saved stepwise q_hat to {output_json}")
    
    # 打印统计信息
    cond_vals = [v for v in q_hat_cond.values() if v > 0]
    uncond_vals = [v for v in q_hat_uncond.values() if v > 0]
    if cond_vals:
        print(f" -> Cond Flow   : Max q_hat = {max(cond_vals):.5f}, Min non-zero q_hat = {min(cond_vals):.5f}")
    if uncond_vals:
        print(f" -> Uncond Flow : Max q_hat = {max(uncond_vals):.5f}, Min non-zero q_hat = {min(uncond_vals):.5f}")
    print(f" -> All List Length : {len(all_list)} steps\n")
    
    # 【核心修改】将 all_list 返回给主程序，用于组装大字典
    return all_list
