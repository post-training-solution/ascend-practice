"""融合路由专家的可选接线。由目标工程提供构造、输入、检查、执行和返回值映射。"""

from functools import wraps


def bind_megamoe(native, *, enabled=False, create=None, prepare=None,
                 validate=None, invoke=None, restore=None):
    """保留 native 的实参形式。函数名和回调约定仅属于此示例。

    create() 构造或取回已有资源。prepare(*args, **kwargs) 逐次取得路由和参数。
    validate(work) 按目标约束检查，失败时抛异常。invoke(resource, work) 调用目标实现。
    可选 restore(result, work) 还原调用方需要的结构。执行中不自动重试或切回。
    """
    if type(enabled) is not bool:
        raise TypeError("parse the option as a boolean before binding")
    if not callable(native):
        raise TypeError("native must be callable")
    if not enabled:
        return native

    for name, fn in (("create", create), ("prepare", prepare),
                     ("validate", validate), ("invoke", invoke)):
        if not callable(fn):
            raise TypeError(f"enabled path requires a callable {name}")
    if restore is not None and not callable(restore):
        raise TypeError("restore must be callable")
    resource = create()

    @wraps(native, updated=())
    def routed(*args, **kwargs):
        work = prepare(*args, **kwargs)
        if validate(work) is False:
            raise ValueError("target validation rejected the routed work")
        result = invoke(resource, work)
        return result if restore is None else restore(result, work)

    return routed


def routes_from_mask(mask_rows, probability_rows, top_k=None):
    """仅供普通序列参考。保留零权重选中项，仓库中的张量转换应使用其可求导操作。

    返回每行按列号排列的 (列号, 原概率对象) 对。top_k 缺省时允许每行数量不同。
    仅适用于列顺序代表专家的布尔掩码。其他格式由 prepare 解释。
    """
    if top_k is not None and (type(top_k) is not int or top_k <= 0):
        raise ValueError("top_k must be a positive integer or None")
    if len(mask_rows) != len(probability_rows):
        raise ValueError("route row counts differ")
    result = []
    for mask, scores in zip(mask_rows, probability_rows):
        if len(mask) != len(scores):
            raise ValueError("mask and score widths differ")
        if any(type(bit) is not bool for bit in mask):
            raise ValueError("this example expects a boolean mask")
        pairs = [(i, scores[i]) for i, selected in enumerate(mask) if selected]
        if top_k is not None and len(pairs) != top_k:
            raise ValueError("each mask row must select exactly K experts")
        result.append(pairs)
    return result
