"""Resize the dense per-Gaussian parameters and their Adam state together."""

import torch


@torch.no_grad()
def resize_population(runner, keep_mask, parent_rows, *, child_values=None, parent_values=None):
    """Keep surviving rows in order, then append one child per selected parent.

    Parent indices refer to rows before pruning. Children inherit parameters
    from their parents, except for the supplied overrides. Child Adam moments
    start at zero. Rewriting a parent parameter also resets its moments for
    that parameter only. Adam's shared step and the optimizer objects survive
    the resize so the trainer's existing learning-rate schedules continue.
    """
    splats = runner.splats
    size = len(splats["means"])
    device = splats["means"].device
    if keep_mask.shape != (size,) or keep_mask.dtype != torch.bool or keep_mask.device != device:
        raise ValueError("keep_mask must be a boolean vector on the splat device, one entry per row")
    if parent_rows.ndim != 1 or parent_rows.dtype != torch.long or parent_rows.device != device:
        raise ValueError("parent_rows must be a vector of int64 indices on the splat device")
    child_count = len(parent_rows)
    if child_count:
        if not torch.all((parent_rows >= 0) & (parent_rows < size)):
            raise ValueError("clone parent outside the original population")
        if not keep_mask[parent_rows].all() or parent_rows.unique().numel() != child_count:
            raise ValueError("clone parents must be distinct surviving rows")
    elif keep_mask.all():
        return

    survivors = keep_mask.nonzero(as_tuple=True)[0]
    if not len(survivors):
        raise ValueError("pruning would remove the entire population")
    child_values = {} if child_values is None else child_values
    parent_values = {} if parent_values is None else parent_values
    for overrides in (child_values, parent_values):
        for name, values in overrides.items():
            param = splats[name]
            if (values.shape != (child_count, *param.shape[1:]) or
                    values.device != param.device or values.dtype != param.dtype):
                raise ValueError(f"{name} overrides must match the shape, dtype and device of the selected rows")

    rows = torch.cat((survivors, parent_rows)) if child_count else survivors
    new_parent_rows = torch.searchsorted(survivors, parent_rows) if parent_values else None
    # Make all replacement tensors before changing any binding. If an allocation
    # fails, all splat tensors and all optimizers still describe the old model.
    replacements = {}
    for name, param in splats.items():
        optimizer = runner.optimizers[name]
        if (len(optimizer.param_groups) != 1 or len(optimizer.param_groups[0]["params"]) != 1 or
                optimizer.param_groups[0]["params"][0] is not param):
            raise ValueError(f"expected one optimizer group bound to the {name} splat parameter")
        if param.shape[0] != size:
            raise ValueError(f"{name} has inconsistent population size")
        values = param.index_select(0, rows)
        if name in parent_values:
            values.index_copy_(0, new_parent_rows, parent_values[name])
        if name in child_values:
            values[len(survivors):].copy_(child_values[name])
        replacement = torch.nn.Parameter(values, requires_grad=param.requires_grad)

        state = {}
        for key, value in optimizer.state.get(param, {}).items():
            if key == "step":
                state[key] = value
                continue
            if not isinstance(value, torch.Tensor) or value.shape != param.shape:
                raise ValueError(f"unexpected Adam state {name}.{key}")
            moment = value.index_select(0, rows)
            if child_count:
                moment[len(survivors):].zero_()
            if name in parent_values:
                moment.index_fill_(0, new_parent_rows, 0)
            state[key] = moment
        replacements[name] = (replacement, state)

    for name, (replacement, state) in replacements.items():
        optimizer = runner.optimizers[name]
        optimizer.state.pop(splats[name], None)
        splats[name] = replacement
        optimizer.param_groups[0]["params"][0] = replacement
        if state:
            optimizer.state[replacement] = state
