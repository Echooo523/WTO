import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
import sympy as sp



def find_k_neighbors(majority_samples, minority_samples, k):
    """
    找出边缘多数类样本和边缘少数类样本。
    """

    # 训练用于找出少数类样本的多数类k近邻
    nn = NearestNeighbors(n_neighbors= k )
    nn.fit(majority_samples)  # 直接使用传入的特征数据训练模型
    distances, indices = nn.kneighbors(minority_samples)
    b_majority_indices = np.unique(indices.flatten())
    b_majority = majority_samples[b_majority_indices]

    # 训练用于找出多数类样本的少数类k近邻
    nn = NearestNeighbors(n_neighbors= k )
    nn.fit(minority_samples)  # 直接使用传入的特征数据训练模型
    distances, indices = nn.kneighbors(majority_samples[b_majority_indices])
    b_minority_indices = np.unique(indices.flatten())
    b_minority = minority_samples[b_minority_indices]

    return majority_samples, minority_samples, b_majority, b_minority



def is_triangle(v1, v2, v3):
    """
    判断由点v1, v2, v3形成的三个点能否构成一个三角形。
    """

    vec0 = np.array(v3) - np.array(v1)
    vec1 = np.array(v2) - np.array(v1)
    dot_product = np.dot(vec0, vec1)
    norm_vec0 = np.dot(vec0, vec0)
    norm_vec1 = np.dot(vec1, vec1)
    denominator = norm_vec0 * norm_vec1 - dot_product * dot_product
    return denominator > 0



def is_point_in_triangle(pt, v1, v2, v3):
    """
    判断点pt是否在由点v1, v2, v3形成的三角形内部。
    """

    vec0 = np.array(v3) - np.array(v1)
    vec1 = np.array(v2) - np.array(v1)
    vec2 = np.array(pt) - np.array(v1)

    dot00 = np.dot(vec0, vec0)
    dot01 = np.dot(vec0, vec1)
    dot02 = np.dot(vec0, vec2)
    dot11 = np.dot(vec1, vec1)
    dot12 = np.dot(vec1, vec2)

    denom = dot00 * dot11 - dot01 * dot01

    if denom == 0:
        return False

    invDenom = 1 / denom
    a = (dot11 * dot02 - dot01 * dot12) * invDenom
    b = (dot00 * dot12 - dot01 * dot02) * invDenom
    c = 1 - a - b

    return (a > 0) and (b > 0) and (c > 0)



def construct_hulls(minority_samples, b_minority, b_majority):
    """
    构造并筛选符合条件的三角形凸包
    """

    con_hulls = []
    maj_num = []

    nn = NearestNeighbors(n_neighbors=3)
    nn.fit(minority_samples)

    _,indices = nn.kneighbors(b_minority)

    n_neighbors = minority_samples[indices[:,1:]]

    for sample,n_samples in zip(b_minority,n_neighbors):
        if is_triangle(sample,n_samples[0],n_samples[1]):
            remove_index = []
            for i,maj_sample in enumerate(b_majority):
                if is_point_in_triangle(maj_sample,sample,n_samples[0],n_samples[1]):
                    remove_index.append(i)

            triangle = tuple(sorted([sample, n_samples[0], n_samples[1]], key=lambda x: np.linalg.norm(x)))

            if len(remove_index) == 0:
                con_hulls.append(triangle)
            else:
                maj_num.append(len(remove_index))  # 改为记录多数类样本的数量
                con_hulls.append(triangle)

    print("构造了:",len(con_hulls),"个凸包,其中含有多数类的凸包有:",len(maj_num),"个，总计含有:",sum(maj_num),"个多数类样本")

    return  con_hulls



def calculate_S(x0,x1,x2):
    """
    计算三角形面积
    """

    # 将输入元组转化为 NumPy 数组
    x0 = np.array(x0)
    x1 = np.array(x1)
    x2 = np.array(x2)
    # 计算向量 a 和向量 b
    a = x1 - x0
    b = x2 - x0
    # 转换为 SymPy 矩阵
    a_vec = sp.Matrix(a)
    b_vec = sp.Matrix(b)

    # 定义外积函数
    def wedge_product(v1, v2):
        d = len(v1)
        result = sp.zeros(d, d)
        for i in range(d):
            for j in range(d):
                result[i, j] = v1[i] * v2[j] - v1[j] * v2[i]
        return result

    # 计算外积
    wedge_product = wedge_product(a_vec, b_vec)
    # 计算外积矩阵所有元素的平方和（模长的平方）
    norm_wedge_product_sq = sum(
        [wedge_product[i, j] ** 2 for i in range(wedge_product.shape[0]) for j in range(wedge_product.shape[1])])
    # 计算模长
    norm_wedge_product = sp.sqrt(norm_wedge_product_sq)
    # 计算三角形的面积（对于高维可以解释为面积的一种推广）
    S = 0.5 * norm_wedge_product

    return S



def min_max_normalize(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    if max_val - min_val == 0:
        # 所有值都相同，返回全1数组
        normalized_arr = np.ones_like(arr)
    else:
        normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr



def check_hulls(con_hulls):
    """
    利用凸包的三角形面积和多数类数量与为凸包赋予权重
    """

    # 定义一个函数来计算一个元组中所有样本点的特征值总和
    def sum_of_features(tup):
        return sum(sum(point) for point in tup)  # 对每个点求和，再将所有点的和加起来

    hull_list = list(con_hulls)
    hull_list.sort(key=sum_of_features)

    S_list = list()
    # N_list = list()
    weight_list = list()

    if len(hull_list) > 0:
        for hull in hull_list:
            x0, x1, x2 = hull

            S = calculate_S(x0,x1,x2)
            S_list.append(S)

        # 将 S_list 和 D_list 转换为 NumPy 数组
        S_np = np.array(S_list).astype(np.float64)

        # 应用归一化
        normalized_S = min_max_normalize(S_np)

        weight_list = [A for A in normalized_S]

    return hull_list,weight_list



def generate_samples_byCons_withWeight(hull_list, weight_list, filtered_minority, filtered_majority):
    """
    在凸包内进行过采样生成新的少数类样本，返回的样本不包含类别信息。
    根据给定的权重列表，每个凸包将根据其权重比例产生相应数量的样本。
    """

    m = len(filtered_majority) - len(filtered_minority)  # 需要生成新样本的总数
    n = len(hull_list)  # 凸包总数
    sum_weight = sum(weight_list)

    if n == 0:
        print("警告：没有形成任何凸包。返回原始少数类样本。\n")
        return filtered_minority  # 如果没有凸包，则返回原始样本

    print("在凸包内总计合成", m, "个新样本,每个凸包内平均需要合成的新样本数量:", m/n, '\n')

    new_samples = []

    for hull_vertices, weight in zip(hull_list, weight_list):
        # 假设 hull_vertices 是 frozenset，需要将其转换为 list
        hull_vertices_array = np.array(list(hull_vertices))

        # 根据权重计算每个凸包需要生成的样本数，四舍五入到最近的整数
        num_samples = int(round(m * (weight / sum_weight)))

        # 确保系数矩阵的列数与顶点数相匹配
        coefficients = np.random.rand(num_samples, len(hull_vertices_array))
        coefficients /= coefficients.sum(axis=1)[:, None]  # 归一化系数

        # 点乘计算新样本的特征
        new_points = np.dot(coefficients, hull_vertices_array)

        new_samples.extend(new_points)  # 直接添加新样本的特征，不包含类别信息

    return new_samples



class CTWSMOTE:

    def __init__(self,k):
        self.k = k

    def fit_sample(self,X,y):
        classes = np.unique(y)
        sizes = [sum(y == c) for c in classes]

        assert len(classes) == len(set(sizes)) == 2

        minority_class = classes[np.argmin(sizes)]
        majority_class = classes[np.argmax(sizes)]

        minority_samples = X[y == minority_class]
        majority_samples = X[y == majority_class]

        filtered_majority, filtered_minority, b_majority, b_minority = find_k_neighbors(majority_samples, minority_samples,k=self.k)

        con_hulls = construct_hulls(filtered_minority, b_minority, b_majority)

        hull_list, weight_list = check_hulls(con_hulls)

        new_samples = generate_samples_byCons_withWeight(hull_list,weight_list,filtered_minority,filtered_majority)

        # 创建新的多数类标签
        majority_labels = np.full((len(filtered_majority),), majority_class)  # 根据新的多数类样本大小填充多数类标签
        # 创建新的少数类标签
        minority_labels = np.full((len(filtered_minority),), minority_class)  # 根据新的少数类样本大小填充少数类标签
        # 创建新样本的类别标签
        new_labels = np.full((len(new_samples),), minority_class)  # 少数类标签填充
        # 合并特征
        X_combined = np.concatenate((filtered_majority, filtered_minority, new_samples), axis=0)
        # 合并标签
        y_combined = np.concatenate((majority_labels, minority_labels, new_labels))

        return X_combined, y_combined



class CTWSMOTESelection:

    def __init__(self, classifier, measure, n_splits=5, k=(5,)):
        self.classifier = classifier
        self.measure = measure
        self.n_splits = n_splits
        self.k = k
        self.best_k = None
        self.skf = StratifiedKFold(n_splits=n_splits)

    def fit_sample(self, X, y):
        self.skf.get_n_splits(X, y)
        best_score = -np.inf

        for k in self.k:
            scores = []
            for train_idx, test_idx in self.skf.split(X, y):
                X_train, y_train = CTWSMOTE(k=k).fit_sample(X[train_idx], y[train_idx])
                classifier = self.classifier.fit(X_train, y_train)
                predictions = classifier.predict(X[test_idx])
                scores.append(self.measure(y[test_idx], predictions))

            score = np.mean(scores)
            if score > best_score:
                self.best_k = k
                best_score = score

        # 使用找到的最佳 k1,k2 值来对整个数据集进行重采样
        return CTWSMOTE(k=self.best_k).fit_sample(X, y)
