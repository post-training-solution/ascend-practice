"""Optional MoonEP wiring. All operations are supplied by the target integration.

The callbacks below are local to this example. They do not describe a vendor API.
The caller selects the original path before constructing a plan when disabled.
"""


def audit_routes(*, owners, slots, selected, placed):
    """Cross-check an offline or sampled routing trace using ordinary mappings.

    owners: logical expert -> owner. slots: execution slot -> (expert, worker).
    selected and placed use the SAME unique route keys, including top-k position,
    and map them respectively to the original expert and the chosen slot.
    Exclude padding, retain selected zero-weight routes. Omit unused spare slots.
    """
    if set(selected) != set(placed):
        raise ValueError("missing or unexpected route")
    for expert, _ in slots.values():
        if expert not in owners:
            raise ValueError("execution slot has no known owner")
    moved, active = 0, set()
    for key, original in selected.items():
        slot = placed[key]
        if slot not in slots:
            raise ValueError("route points to an unavailable slot")
        expert, worker = slots[slot]
        if expert != original:
            raise ValueError("replica changed the selected expert")
        if worker != owners[expert]:
            moved += 1
            active.add(slot)
    return dict(routes=len(selected), moved=moved, active_replicas=len(active))


class GradientReturn:
    """One ticket per forward and backward pair, including empty participants."""

    def __init__(self, plan, callback):
        self.plan = plan
        self._callback = callback
        self._complete = False

    def consume(self, gradients):
        """Invoke the group's return operation exactly once, with the original plan."""
        if self._callback is None:
            raise RuntimeError("gradient return already attempted for this plan")
        callback, self._callback = self._callback, None
        # A failed collective must not be retried locally.
        result = callback(self.plan, gradients)
        self._complete = True
        return result

    def verify_consumed(self):
        """Call at the end of a backward pass that requires an explicit return."""
        if not self._complete:
            raise RuntimeError("replica gradients have not been returned")


def execute_planned(*, plan, check, prefetch, execute, restore, return_gradients,
                    retain_plan=None):
    """Run one target-defined placement plan and provide its explicit backward hook.

    check(plan) raises on incompatible inputs. prefetch(plan) returns transient
    weights, or pass None when execute handles fetching. execute(plan, weights)
    performs the selected path once. restore(plan, result) restores token order
    and trims padding, or simply returns an already combined result.
    Supply return_gradients(plan, gradients) for explicit backward only.
    Pass None if the target's differentiation path already returns gradients.
    """
    for hook in (check, execute, restore):
        if not callable(hook):
            raise TypeError("check, execute, and restore must be callable")
    for hook in (prefetch, return_gradients, retain_plan):
        if hook is not None and not callable(hook):
            raise TypeError("optional operations must be callable or None")
    # A backend can retain a device handle or snapshot mutable metadata. Without
    # this hook, the caller owns an immutable plan for the entire operation.
    if retain_plan is not None:
        plan = retain_plan(plan)
    if check(plan) is False:
        raise ValueError("invalid execution plan")
    weights = None if prefetch is None else prefetch(plan)
    result = restore(plan, execute(plan, weights))
    ticket = None if return_gradients is None else GradientReturn(plan, return_gradients)
    return result, ticket
