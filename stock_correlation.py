import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, signal
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from pyitlib import discrete_random_variable as drv  # 用于计算标准化互信息(替代MIC)
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests, ccf, adfuller  # 用于格兰杰因果、互相关和平稳性检验
import pywt  # 用于小波相干
import seaborn as sns  # 用于可视化相关系数矩阵
import warnings

# 忽略警告
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def distance_correlation(x, y):
    """手动实现距离相关(dCor)计算，替代dcor库"""
    # 确保输入是1D数组
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    n = len(x)
    if n <= 1:
        return np.nan

    # 计算绝对距离矩阵，使用广播避免不必要的复制
    x_distance = np.abs(x[:, None] - x[None, :])
    y_distance = np.abs(y[:, None] - y[None, :])

    # 计算距离中心矩阵
    x_mean = np.mean(x_distance, axis=0)
    y_mean = np.mean(y_distance, axis=0)
    x_total_mean = np.mean(x_mean)
    y_total_mean = np.mean(y_mean)

    x_center = x_distance - x_mean[:, None] - x_mean[None, :] + x_total_mean
    y_center = y_distance - y_mean[:, None] - y_mean[None, :] + y_total_mean

    # 计算距离协方差
    dcov_squared = np.sum(x_center * y_center) / (n ** 2)
    dcov = np.sqrt(np.abs(dcov_squared))  # 距离协方差的平方根，确保非负

    # 计算距离方差
    dx = np.sqrt(np.sum(x_center ** 2) / (n ** 2))
    dy = np.sqrt(np.sum(y_center ** 2) / (n ** 2))

    # 计算距离相关
    if dx * dy > 1e-9:
        dcor = dcov / (dx * dy)
    else:
        dcor = 0.0

    return dcor

# 手动计算转移熵 Transfer Entropy，因为 pyitlib 没有 information_transfer 函数
def transfer_entropy(x, y, delay=1, bins=32):
    """
    手动计算转移熵 Transfer Entropy
    TE(X->Y) = sum(P(y_t, y_{t-1}, x_{t-1}) * log(P(y_t|y_{t-1}, x_{t-1}) / P(y_t|y_{t-1})))
    """
    # 确保输入是一维数组
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    
    # 确保长度相同
    min_len = min(len(x), len(y))
    x = x[-min_len:]
    y = y[-min_len:]
    
    # 至少需要3个点来计算转移熵
    if min_len < 3:
        return np.nan
    
    # 创建时间序列的延迟版本
    y_curr = y[delay:]      # y_t
    y_past = y[:-delay]     # y_{t-1}
    x_past = x[:-delay]     # x_{t-1}
    
    # 确保所有序列长度相同
    min_len = min(len(y_curr), len(y_past), len(x_past))
    y_curr = y_curr[:min_len]
    y_past = y_past[:min_len]
    x_past = x_past[:min_len]
    
    if min_len < 1:
        return np.nan
    
    # 离散化数据，使用 bins+1 个边界并剪裁到 [0, bins-1]
    eps = 1e-12
    try:
        edges_x = np.linspace(np.min(x_past), np.max(x_past), bins + 1)
        edges_y = np.linspace(np.min(y_past), np.max(y_past), bins + 1)
        edges_yc = np.linspace(np.min(y_curr), np.max(y_curr), bins + 1)
    except Exception:
        return np.nan

    x_past_disc = np.clip(np.digitize(x_past, edges_x) - 1, 0, bins - 1)
    y_past_disc = np.clip(np.digitize(y_past, edges_y) - 1, 0, bins - 1)
    y_curr_disc = np.clip(np.digitize(y_curr, edges_yc) - 1, 0, bins - 1)

    # 使用 np.bincount 构造联合直方图以避免 histogramdd 的范围/边界问题
    N = len(y_curr_disc)
    if N == 0:
        return np.nan

    idx_joint = (y_curr_disc.astype(np.int64) * bins * bins +
                 y_past_disc.astype(np.int64) * bins +
                 x_past_disc.astype(np.int64))
    joint_counts = np.bincount(idx_joint, minlength=bins**3).astype(float).reshape((bins, bins, bins))
    joint_total = joint_counts.sum()
    if joint_total <= 0:
        return 0.0
    joint_prob = joint_counts / (joint_total + eps)

    idx_yx = (y_past_disc.astype(np.int64) * bins + x_past_disc.astype(np.int64))
    yx_counts = np.bincount(idx_yx, minlength=bins**2).astype(float).reshape((bins, bins))
    yx_total = yx_counts.sum()
    yx_prob = yx_counts / (yx_total + eps) + eps

    idx_yy = (y_curr_disc.astype(np.int64) * bins + y_past_disc.astype(np.int64))
    yy_counts = np.bincount(idx_yy, minlength=bins**2).astype(float).reshape((bins, bins))
    yy_total = yy_counts.sum()
    yy_prob = yy_counts / (yy_total + eps)
    y_past_prob = yy_prob.sum(axis=0) + eps

    # 计算条件概率
    cond_prob = joint_prob / yx_prob[None, :, :]
    cond_prob_y = yy_prob / y_past_prob[None, :]

    # 向量化计算转移熵（使用广播计算比值）
    denom = cond_prob_y[:, :, None]
    safe_denom = denom.copy()
    safe_denom[safe_denom == 0] = eps

    ratio = cond_prob / safe_denom
    valid = (joint_prob > 0) & (ratio > 0) & np.isfinite(ratio)
    if not np.any(valid):
        return 0.0

    te = np.sum(joint_prob[valid] * np.log2(ratio[valid]))
    return te


def _is_stationary(series):
    """顶级平稳性检查函数，供多处复用"""
    series = np.asarray(series).ravel()
    if len(series) < 10:
        return True
    try:
        result = adfuller(series)
        return result[1] < 0.05
    except Exception:
        return True


def _safe_pearson(x, y):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    if len(x) == 0 or len(y) == 0:
        return np.nan
    # 对齐并去除 NaN
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x = x[mask]
    y = y[mask]
    if len(x) < 2 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return np.nan
    cov = np.cov(x, y, ddof=0)
    if cov.shape == (2, 2):
        denom = np.nanstd(x) * np.nanstd(y)
        if denom == 0:
            return np.nan
        return cov[0, 1] / denom
    return np.nan


def _safe_spearman(x, y):
    try:
        res = stats.spearmanr(x, y)
        return res[0]
    except Exception:
        return np.nan


def _safe_kendall(x, y):
    try:
        res = stats.kendalltau(x, y)
        return res[0]
    except Exception:
        return np.nan


def _safe_nmi(x, y, num_bins=10):
    # 处理常数序列或短序列
    try:
        x = np.asarray(x).ravel()
        y = np.asarray(y).ravel()
        mask = (~np.isnan(x)) & (~np.isnan(y))
        x = x[mask]
        y = y[mask]
        if len(x) < 2 or len(y) < 2:
            return np.nan
        if np.nanmin(x) == np.nanmax(x) or np.nanmin(y) == np.nanmax(y):
            return 0.0
        edges_x = np.linspace(np.nanmin(x), np.nanmax(x), num_bins + 1)
        edges_y = np.linspace(np.nanmin(y), np.nanmax(y), num_bins + 1)
        xd = np.clip(np.digitize(x, edges_x) - 1, 0, num_bins - 1)
        yd = np.clip(np.digitize(y, edges_y) - 1, 0, num_bins - 1)
        return drv.information_mutual_normalised(xd, yd)
    except Exception:
        return np.nan

def calculate_all_correlations(df, product_columns):
    """计算所有产品两两之间的相关性"""
    all_results = []
    products = list(product_columns)
    # 预计算可复用项以减少重复计算
    # 1) 收益率（用于动态相关）
    returns = df[products].pct_change()

    # 2) 均值中心化序列（用于CCF）
    mean_centered = {col: (df[col].values - np.nanmean(df[col].values)) for col in products}

    # 3) 小波CWT及功率缓存（用于小波相干）
    scales = np.arange(3, 21)
    cwt_cache = {}
    for col in products:
        try:
            coeffs, freqs = pywt.cwt(df[col].values, scales, 'morl')
            cwt_cache[col] = (coeffs, np.abs(coeffs)**2)
        except Exception:
            cwt_cache[col] = None

    # 4) 用于NMI的离散化（10 bins）缓存
    digitized_10 = {}
    num_bins_nmi = 10
    for col in products:
        vals = df[col].values
        try:
            edges = np.linspace(np.nanmin(vals), np.nanmax(vals), num_bins_nmi+1)
            digitized_10[col] = np.digitize(vals, edges) - 1
        except Exception:
            digitized_10[col] = None

    # 5) 平稳性与差分缓存（用于格兰杰）
    stationary = {}
    diffed = {}
    for col in products:
        vals = df[col].values
        stationary[col] = _is_stationary(vals)
        diffed[col] = np.diff(vals) if not stationary[col] else vals

    # 6) 组装缓存字典
    caches = {
        'returns': returns,
        'mean_centered': mean_centered,
        'cwt_cache': cwt_cache,
        'digitized_10': digitized_10,
        'stationary': stationary,
        'diffed': diffed
    }

    for i in range(len(products)):
        for j in range(i+1, len(products)):
            col1 = products[i]
            col2 = products[j]
            print(f"\n计算 {col1} 与 {col2} 的相关性...")
            correlations = calculate_correlations(df, col1, col2, caches)
            # 整理结果
            result = {'产品1': col1, '产品2': col2}
            result.update(correlations)
            all_results.append(result)
    
    return all_results

def calculate_correlations(df, col1, col2, caches=None):
    """计算两个列之间的14种相关性指标，支持传入缓存以减少重复计算"""
    x = df[col1].values
    y = df[col2].values
    
    # 确保x和y的数据长度一致
    min_length = min(len(x), len(y))
    x = x[:min_length]
    y = y[:min_length]
    
    # 只保留两个序列都有有效数据的位置
    mask = (~np.isnan(x)) & (~np.isnan(y))
    x = x[mask]
    y = y[mask]
    
    # 如果有效数据点少于3个，返回所有NaN值
    if len(x) < 3:
        return {k: np.nan for k in ['皮尔逊(r)', '决定系数(R²)', '斯皮尔曼(rho)', '肯德尔(τ)', 
                                    '距离相关(dCor)', '最大信息系数(MIC)', '转移熵(TE)', '信息增益(IG)', 
                                    '余弦相似性(Cosine)', '互相关(CCF)', '小波相干', '格兰杰因果', 
                                    '动态条件相关(DCC)', '风险相关性']}

    correlations = {}

    # 1. 皮尔逊相关系数 (r) - 使用安全实现以处理常数序列和 NaN
    correlations['皮尔逊(r)'] = _safe_pearson(x, y)

    # 2. 决定系数 (R²)
    try:
        correlations['决定系数(R²)'] = correlations['皮尔逊(r)'] ** 2
    except Exception:
        correlations['决定系数(R²)'] = np.nan

    # 3. 斯皮尔曼相关系数 (rho)
    correlations['斯皮尔曼(rho)'] = _safe_spearman(x, y)

    # 4. 肯德尔相关系数 (τ)
    correlations['肯德尔(τ)'] = _safe_kendall(x, y)

    # 5. 标准化互信息 (NMI) - 使用安全实现
    try:
        if caches and caches.get('digitized_10'):
            xd = caches['digitized_10'].get(col1)
            yd = caches['digitized_10'].get(col2)
            if xd is not None and yd is not None:
                # caches store discretized over full series; align lengths before computing
                mask = (~np.isnan(x)) & (~np.isnan(y))
                xd_al = np.asarray(xd)[mask]
                yd_al = np.asarray(yd)[mask]
                correlations['标准化互信息(NMI)'] = _safe_nmi(xd_al, yd_al, num_bins=10)
            else:
                correlations['标准化互信息(NMI)'] = _safe_nmi(x, y, num_bins=10)
        else:
            correlations['标准化互信息(NMI)'] = _safe_nmi(x, y, num_bins=10)
    except Exception as e:
        correlations['标准化互信息(NMI)'] = np.nan
        print(f"计算NMI时出错: {e}")

    # 6. 距离相关 (dCor)
    try:
        correlations['距离相关(dCor)'] = distance_correlation(x, y)
    except Exception as e:
        correlations['距离相关(dCor)'] = np.nan
        print(f"计算dCor时出错: {e}")

    # 7. 简单相关 (替代偏相关)
    correlations['简单相关(替代偏相关)'] = correlations.get('皮尔逊(r)', np.nan)

    # 8. 互相关 (CCF) - 使用缓存的均值中心化序列
    try:
        if caches and 'mean_centered' in caches:
            mc1 = caches['mean_centered'].get(col1)
            mc2 = caches['mean_centered'].get(col2)
            if mc1 is not None and mc2 is not None:
                ccf_values = ccf(mc1, mc2)
            else:
                ccf_values = ccf(x - np.nanmean(x), y - np.nanmean(y))
        else:
            ccf_values = ccf(x - np.nanmean(x), y - np.nanmean(y))
        correlations['互相关(CCF)'] = np.max(np.abs(ccf_values))
    except Exception as e:
        correlations['互相关(CCF)'] = np.nan
        print(f"计算CCF时出错: {e}")

    # 9. 小波相干 (Wavelet) - 使用缓存的CWT结果
    try:
        coeffs1 = coeffs2 = None
        if caches and 'cwt_cache' in caches:
            c1 = caches['cwt_cache'].get(col1)
            c2 = caches['cwt_cache'].get(col2)
            if c1 is not None and c2 is not None:
                coeffs1, power1 = c1
                coeffs2, power2 = c2
        if coeffs1 is None or coeffs2 is None:
            scales = np.arange(3, 21)
            coeffs1, _ = pywt.cwt(x, scales, 'morl')
            coeffs2, _ = pywt.cwt(y, scales, 'morl')

        cross_wavelet = coeffs1 * np.conj(coeffs2)
        wavelet1_power = np.abs(coeffs1)**2 + 1e-10
        wavelet2_power = np.abs(coeffs2)**2 + 1e-10
        coherence = np.abs(cross_wavelet) / np.sqrt(wavelet1_power * wavelet2_power)
        mean_coherence_by_scale = np.mean(coherence, axis=1)
        correlations['小波相干(Wavelet)'] = np.mean(mean_coherence_by_scale)
    except Exception as e:
        correlations['小波相干(Wavelet)'] = np.nan
        print(f"计算小波相干时出错: {e}")

    # 10. 动态相关性 - 使用缓存的returns
    try:
        if caches and 'returns' in caches:
            returns = caches['returns'][[col1, col2]].dropna()
        else:
            returns = df[[col1, col2]].pct_change().dropna()
        window_size = min(20, len(returns))
        if window_size >= 3:
            rolling_corr = returns[col1].rolling(window=window_size).corr(returns[col2])
            correlations['动态相关性'] = rolling_corr.mean()
        else:
            correlations['动态相关性'] = np.nan
    except Exception as e:
        correlations['动态相关性'] = np.nan
        print(f"计算动态相关性时出错: {e}")

    # 11. 格兰杰因果关系 (Granger) - 使用缓存的平稳性/差分结果
    try:
        x_copy = x.copy()
        y_copy = y.copy()
        if caches and 'stationary' in caches and 'diffed' in caches:
            if not caches['stationary'].get(col1, True):
                x_copy = caches['diffed'].get(col1, np.diff(x_copy))
            if not caches['stationary'].get(col2, True):
                y_copy = caches['diffed'].get(col2, np.diff(y_copy))
        else:
            if not _is_stationary(x_copy):
                x_copy = np.diff(x_copy)
            if not _is_stationary(y_copy):
                y_copy = np.diff(y_copy)

        min_len = min(len(x_copy), len(y_copy))
        if min_len > 10:
            x_copy = x_copy[-min_len:]
            y_copy = y_copy[-min_len:]
            data = pd.DataFrame({'y': y_copy, 'x': x_copy})
            test_result_xy = grangercausalitytests(data[['y', 'x']], maxlag=2, verbose=False)
            test_result_yx = grangercausalitytests(data[['x', 'y']], maxlag=2, verbose=False)
            min_p_value_xy = min([test_result_xy[lag][0]['ssr_chi2test'][1] for lag in range(1, 3)])
            min_p_value_yx = min([test_result_yx[lag][0]['ssr_chi2test'][1] for lag in range(1, 3)])
            correlations['格兰杰因果(p值)'] = min(min_p_value_xy, min_p_value_yx)
        else:
            correlations['格兰杰因果(p值)'] = np.nan
    except Exception as e:
        correlations['格兰杰因果(p值)'] = np.nan
        print(f"计算格兰杰因果时出错: {e}")

    # 12. 转移熵 (TE)
    try:
        # 在计算转移熵前，去除任一序列为 NaN 的时间点并对齐
        x_te = np.asarray(x).ravel()
        y_te = np.asarray(y).ravel()
        mask = (~np.isnan(x_te)) & (~np.isnan(y_te))
        x_clean = x_te[mask]
        y_clean = y_te[mask]

        if len(x_clean) < 3 or len(y_clean) < 3:
            correlations['转移熵(TE)'] = np.nan
        else:
            te_xy = transfer_entropy(y_clean, x_clean)
            te_yx = transfer_entropy(x_clean, y_clean)
            correlations['转移熵(TE)'] = max(te_xy, te_yx)
    except Exception as e:
        correlations['转移熵(TE)'] = np.nan
        print(f"计算转移熵时出错: {e}")

    # 13. Copula (尾部相关) - 使用Kendall tau作为替代
    correlations['Copula(尾部相关)'] = correlations.get('肯德尔(τ)', np.nan)

    # 14. 符号相关 (Sign)
    try:
        sign_x = np.sign(np.diff(x))
        sign_y = np.sign(np.diff(y))
        nonzero_mask = (sign_x != 0) & (sign_y != 0)
        if np.sum(nonzero_mask) > 0:
            correlations['符号相关(Sign)'] = np.mean(sign_x[nonzero_mask] == sign_y[nonzero_mask])
        else:
            correlations['符号相关(Sign)'] = np.nan
    except Exception as e:
        correlations['符号相关(Sign)'] = np.nan
        print(f"计算符号相关时出错: {e}")

    return correlations

def visualize_correlation_matrices(results_df, product_columns):
    """可视化不同类型的相关系数矩阵"""
    # 获取所有相关系数类型（排除产品1和产品2列）
    correlation_types = [col for col in results_df.columns if col not in ['产品1', '产品2']]
    
    print(f"\n将生成以下{len(correlation_types)}种相关系数的热力图:")
    for corr_type in correlation_types:
        print(f"- {corr_type}")

    for corr_type in correlation_types:
        # 创建相关系数矩阵
        corr_matrix = pd.DataFrame(index=product_columns, columns=product_columns)
        
        for i, product1 in enumerate(product_columns):
            for j, product2 in enumerate(product_columns):
                if i == j:
                    corr_matrix.loc[product1, product2] = 1.0
                elif i < j:
                    # 查找对应的结果
                    row = results_df[(results_df['产品1'] == product1) & (results_df['产品2'] == product2)]
                    if not row.empty and corr_type in row.columns:
                        corr_value = row[corr_type].values[0]
                        if pd.isna(corr_value):
                            # 如果值为NaN，在对角线上为1，其他位置为0
                            corr_matrix.loc[product1, product2] = 0.0
                            corr_matrix.loc[product2, product1] = 0.0
                        else:
                            corr_matrix.loc[product1, product2] = corr_value
                            corr_matrix.loc[product2, product1] = corr_value
                else:
                    # i > j 的情况，直接复制对称值
                    corr_matrix.loc[product1, product2] = corr_matrix.loc[product2, product1]
        
        # 可视化
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix.astype(float), annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt='.3f')
        plt.title(f'{corr_type} 相关系数矩阵')
        plt.tight_layout()
        
        # 处理文件名中的特殊字符
        safe_corr_type = corr_type.replace('(', '_').replace(')', '_').replace('²', '2')
        # 注释掉保存图像的代码以取消保存所有可视化图
        # plt.savefig(f'{safe_corr_type}_相关系数矩阵.png', dpi=300, bbox_inches='tight')
        plt.show()  # 显示图像而不是保存
        plt.close()
        print(f"已显示 {corr_type} 相关系数矩阵可视化图。")

def generate_correlation_report(results_df, product_columns):
    """根据相关性分析结果自动生成综合分析报告"""
    # 指标分类
    linear_cols = ['皮尔逊(r)', '决定系数(R²)', '斯皮尔曼(rho)', '肯德尔(τ)', '简单相关(替代偏相关)']
    nonlinear_cols = ['标准化互信息(NMI)', '距离相关(dCor)', '小波相干(Wavelet)']
    dynamic_cols = ['互相关(CCF)', '动态相关性', '格兰杰因果(p值)', '转移熵(TE)']
    special_cols = ['Copula(尾部相关)', '符号相关(Sign)']
    
    # 计算所有组合的综合得分
    combinations = []
    for _, row in results_df.iterrows():
        # 线性得分（取绝对值）
        linear_vals = [abs(row[col]) for col in linear_cols if pd.notna(row[col])]
        linear_score = np.mean(linear_vals) if linear_vals else 0
        
        # 非线性得分
        nonlinear_vals = [row[col] for col in nonlinear_cols if pd.notna(row[col])]
        nonlinear_score = np.mean(nonlinear_vals) if nonlinear_vals else 0
        
        # 动态得分（格兰杰因果p值转换为得分）
        dynamic_vals = []
        for col in dynamic_cols:
            if pd.notna(row[col]):
                if col == '格兰杰因果(p值)':
                    # p值越小，得分越高（最多为1）
                    dynamic_vals.append(max(0, 1 - row[col]))  
                else:
                    dynamic_vals.append(abs(row[col]))  # 取绝对值
        dynamic_score = np.mean(dynamic_vals) if dynamic_vals else 0
        
        # 特殊得分
        special_vals = [abs(row[col]) for col in special_cols if pd.notna(row[col])]
        special_score = np.mean(special_vals) if special_vals else 0
        
        # 综合得分
        overall_score = np.mean([linear_score, nonlinear_score, dynamic_score, special_score])
        
        combinations.append({
            '产品1': row['产品1'],
            '产品2': row['产品2'],
            '线性得分': linear_score,
            '非线性得分': nonlinear_score,
            '动态得分': dynamic_score,
            '特殊得分': special_score,
            '综合得分': overall_score
        })
    
    combinations_df = pd.DataFrame(combinations)
    combinations_df = combinations_df.sort_values(by='综合得分', ascending=False).reset_index(drop=True)
    
    print("\n" + "="*60)
    print("相关性分析综合报告")
    print("="*60)
    
    # 输出前10强相关性组合
    print("\n1. 前10强相关性组合:")
    for idx, row in combinations_df.head(10).iterrows():
        print(f"   {idx+1}. {row['产品1']} 和 {row['产品2']} (综合得分: {row['综合得分']:.4f})")
    
    # 输出各分类指标的统计信息
    print("\n2. 各分类指标统计:")
    for col in ['线性得分', '非线性得分', '动态得分', '特殊得分']:
        print(f"   {col}: 平均 = {combinations_df[col].mean():.4f}, 最大 = {combinations_df[col].max():.4f}, 最小 = {combinations_df[col].min():.4f}")
    
    # 输出各产品的相关性分析
    print("\n3. 各产品相关性分析:")
    for product in product_columns:
        # 获取与该产品相关的所有组合
        product_combinations = combinations_df[(combinations_df['产品1'] == product) | (combinations_df['产品2'] == product)]
        avg_score = product_combinations['综合得分'].mean()
        max_corr_product = product_combinations.head(1)
        if not max_corr_product.empty:
            other_product = max_corr_product['产品2'].values[0] if max_corr_product['产品1'].values[0] == product else max_corr_product['产品1'].values[0]
            max_score = max_corr_product['综合得分'].values[0]
            print(f"   {product}: 平均相关性得分 = {avg_score:.4f}, 最强相关产品 = {other_product} (得分: {max_score:.4f})")
        else:
            print(f"   {product}: 平均相关性得分 = {avg_score:.4f}")
    
    print("\n" + "="*60)
    print("报告结束")
    print("="*60)

def generate_comprehensive_report(results_df, etf_names, data_types):
    """根据所有指标的相关性分析结果自动生成综合分析报告"""
    print("\n" + "="*60)
    print("股价相关性综合分析报告")
    print("="*60)
    
    # 1. 整体统计信息
    print("\n1. 整体统计信息:")
    print(f"   参与分析的ETF产品数量: {len(etf_names)}")
    print(f"   分析的指标类型: {', '.join(data_types)}")
    print(f"   总分析组合数: {len(results_df)}")
    
    # 2. 各指标的综合相关系数统计
    print("\n2. 各指标综合相关系数统计:")
    for data_type in data_types:
        type_results = results_df[results_df['指标类型'] == data_type]
        if not type_results.empty:
            avg_corr = type_results['综合相关系数'].mean()
            max_corr = type_results['综合相关系数'].max()
            min_corr = type_results['综合相关系数'].min()
            print(f"   {data_type}: 平均 = {avg_corr:.4f}, 最大 = {max_corr:.4f}, 最小 = {min_corr:.4f}")
    
    # 3. 按产品对统计的最高综合相关系数
    print("\n3. 产品对最高综合相关系数:")
    # 为每个产品对找到最高的综合相关系数
    product_pairs = results_df.groupby(['产品1', '产品2'])
    top_pairs = []
    for pair, group in product_pairs:
        max_corr = group['综合相关系数'].max()
        best_indicator = group.loc[group['综合相关系数'].idxmax()]['指标类型']
        top_pairs.append({
            '产品1': pair[0],
            '产品2': pair[1],
            '最高综合相关系数': max_corr,
            '最佳指标': best_indicator
        })
    
    top_pairs_df = pd.DataFrame(top_pairs)
    top_pairs_df = top_pairs_df.sort_values(by='最高综合相关系数', ascending=False).reset_index(drop=True)
    
    for idx, row in top_pairs_df.head(10).iterrows():
        print(f"   {idx+1}. {row['产品1']} 和 {row['产品2']}: {row['最高综合相关系数']:.4f} ({row['最佳指标']})")
    
    # 4. 各产品的相关性分析
    print("\n4. 各产品相关性分析:")
    for etf_name in etf_names:
        # 获取与该产品相关的所有组合
        product_results = results_df[(results_df['产品1'].str.contains(etf_name)) | (results_df['产品2'].str.contains(etf_name))]
        if not product_results.empty:
            avg_corr = product_results['综合相关系数'].mean()
            max_corr = product_results['综合相关系数'].max()
            print(f"   {etf_name}: 平均相关性 = {avg_corr:.4f}, 最高相关性 = {max_corr:.4f}")
    
    print("\n" + "="*60)
    print("报告结束")
    print("="*60)

def main():
    """主函数"""
    print("=" * 60)
    print("股价相关性分析程序")
    print("=" * 60)

    # 读取数据
    file_path = r"c:\Users\maiyi\Desktop\股价相关性.xlsx"
    print(f"正在读取文件: {file_path}")
    
    # 读取Excel文件的前几行来获取ETF名称
    df_header = pd.read_excel(file_path, header=None, nrows=10)
    
    # 提取ETF产品名称（在"证券简称"单元格的右边一个单元格）
    etf_names = []
    for i in range(df_header.shape[1]):
        if pd.notna(df_header.iloc[3, i]) and df_header.iloc[3, i] == '证券简称':
            # ETF名称在"证券简称"的右边一个单元格
            if i + 1 < df_header.shape[1] and pd.notna(df_header.iloc[3, i + 1]):
                etf_names.append(df_header.iloc[3, i + 1])
    
    # 确保只有13个ETF产品
    etf_names = etf_names[:13]
    print(f"\n已找到{len(etf_names)}个ETF产品:")
    for i, name in enumerate(etf_names):
        print(f"{i+1}. {name}")
    
    # 提取数据类型
    data_types = ['前收盘价', '开盘价', '最高价', '最低价', '收盘价', '成交量']
    
    # 读取每个ETF的完整数据（包括日期）
    etf_data_dict = {}
    for i, etf_name in enumerate(etf_names):
        # 计算该ETF产品的数据列索引
        etf_start_col = i * 7
        
        # 读取该ETF产品的所有列（包括日期）
        df_etf = pd.read_excel(file_path, header=None, skiprows=6, usecols=range(etf_start_col, etf_start_col + 7))
        
        # 设置列名
        df_etf.columns = ['日期'] + [f"{etf_name}_{data_type}" for data_type in data_types]
        
        # 将日期列转换为日期类型
        df_etf['日期'] = pd.to_datetime(df_etf['日期'], errors='coerce')
        
        # 将所有数据列转换为数值类型
        for col in df_etf.columns[1:]:
            df_etf[col] = pd.to_numeric(df_etf[col], errors='coerce')
        
        # 处理空格数据
        df_etf = df_etf.replace(' ', np.nan)
        
        # 删除全为空的行
        df_etf = df_etf.dropna(how='all')
        
        # 保存到字典中
        etf_data_dict[etf_name] = df_etf
    
    print(f"\n数据处理完成，每个ETF产品保留了各自的完整数据")
    
    # 定义相关性指标的权重
    correlation_weights = {
        '皮尔逊(r)': 0.15,
        '决定系数(R²)': 0.15,
        '斯皮尔曼(rho)': 0.10,
        '肯德尔(τ)': 0.10,
        '距离相关(dCor)': 0.10,
        '标准化互信息(NMI)': 0.05,
        '互相关(CCF)': 0.05,
        '转移熵(TE)': 0.05,
        '最大信息系数(MIC)': 0.05,
        '余弦相似性(Cosine)': 0.05,
        '符号相关(Sign)': 0.05,
        '动态相关性': 0.05
    }
    
    # 计算所有指标的综合相关性
    print("\n开始计算所有指标的综合相关性...")
    all_results = []
    
    # 遍历所有ETF对
    for i in range(len(etf_names)):
        for j in range(i + 1, len(etf_names)):
            etf1 = etf_names[i]
            etf2 = etf_names[j]
            
            print(f"\n正在分析 {etf1} 与 {etf2} 的相关性...")
            
            # 获取两个ETF的数据
            df1 = etf_data_dict[etf1]
            df2 = etf_data_dict[etf2]
            
            # 遍历所有6个指标
            for data_type in data_types:
                print(f"  正在分析 {data_type} 数据...")
                
                # 获取两个ETF的特定指标数据
                col1 = f"{etf1}_{data_type}"
                col2 = f"{etf2}_{data_type}"
                
                # 按日期对齐数据
                merged_df = pd.merge(df1[['日期', col1]], df2[['日期', col2]], on='日期', how='inner')
                
                # 检查是否有足够的数据点
                if len(merged_df) < 3:
                    print(f"    警告：{data_type} 数据不足，跳过分析")
                    continue
                
                # 计算相关性
                results = calculate_all_correlations(merged_df, [col1, col2])
                
                # 计算综合相关性系数
                综合相关系数 = 0.0
                有效权重 = 0.0
                
                for corr_type, weight in correlation_weights.items():
                    if corr_type in results[0] and not pd.isna(results[0][corr_type]):
                        综合相关系数 += results[0][corr_type] * weight
                        有效权重 += weight
                
                if 有效权重 > 0:
                    综合相关系数 /= 有效权重
                else:
                    综合相关系数 = np.nan
                
                # 添加综合相关性系数到结果
                for result in results:
                    result['综合相关系数'] = 综合相关系数
                    result['权重总和'] = 有效权重
                    result['指标类型'] = data_type
                    all_results.append(result)
    
    # 保存结果
    results_df = pd.DataFrame(all_results)
    output_file = "相关性分析结果.xlsx"
    results_df.to_excel(output_file, index=False, engine='openpyxl')
    print(f"\n\n相关性分析结果已保存到: {output_file}")
    
    # 生成综合报告
    print("\n生成综合分析报告...")
    generate_comprehensive_report(results_df, etf_names, data_types)
    
    print("\n程序执行完毕！")

if __name__ == "__main__":
    main()