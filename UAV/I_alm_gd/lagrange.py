import torch

def simple_lagrange(batch_size, device,
                    lr,
                    optim_vars,
                    objectives, constraints,
                    grad_clip: float = 1.0):
    
    n_active_constraints = constraints.shape[1]

    #  ---- Initialize Lagrange Multipliers ----

    lambdas = torch.ones(batch_size, n_active_constraints, device=device) * 1e6

    # ---- Construct Lagrangian Loss for each batch ----

    L = torch.sum(objectives, dim=1) + torch.sum(lambdas * constraints, dim=1)

    # ---- Compute Gradients of Lagrangians wrt Optim Variables ----

    var_tensors = list(optim_vars.values())
    var_keys = list(optim_vars.keys())

    grads = torch.autograd.grad(
        outputs=L,
        inputs=var_tensors,
        grad_outputs=torch.ones_like(L),
        retain_graph=False,
        create_graph=False,
        allow_unused=True
    )

    # Simple gradient clipping by global norm
    with torch.no_grad():
        grad_norm = 0.0
        if grad_clip is not None and grad_clip > 0:
            # accumulate total norm
            total_sq = None
            for g in grads:
                if g is not None:
                    s = (g*g).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                total_norm = torch.sqrt(total_sq)
                grad_norm = float(total_norm.detach().cpu())
                if total_norm > grad_clip:
                    scale = (grad_clip / (total_norm + 1e-12))
                    grads = [g*scale if g is not None else None for g in grads]
        else:
            # compute norm for logging even if not clipping
            total_sq = None
            for g in grads:
                if g is not None:
                    s = (g*g).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                grad_norm = float(torch.sqrt(total_sq).detach().cpu())

    # ---- Gradient Descent ---- 

    with torch.no_grad():
        for i, key in enumerate(var_keys):
            if grads[i] is not None:
                optim_vars[key] -= lr * grads[i]

    return optim_vars, L, grad_norm





def adaptive_lagrange(
    optim_vars,
    lambdas,
    objectives,
    constraints,
    lr_primal,
    gamma=1e-1,
    c_cap: float = 5.0,
    grad_clip: float = 1.0
):
    
    # Detach lambdas to avoid gradients flowing back to them from the primal update
    lambdas_detached = lambdas.detach()

    # ---- Construct Lagrangian ----
    L = torch.sum(objectives, dim=1) + torch.sum(lambdas_detached * constraints, dim=1)

    # ---- Compute Gradients of Lagrangian wrt Optim Variables ----
    var_tensors = list(optim_vars.values())

    for var in var_tensors:
        if var.grad is not None:
            var.grad.zero_()

    grads_primal = torch.autograd.grad(
        outputs=L.sum(),
        inputs=var_tensors,
        retain_graph=False,
        create_graph=False,
        allow_unused=True
    )

    # Simple gradient clipping by global norm
    with torch.no_grad():
        grad_norm = 0.0
        if grad_clip is not None and grad_clip > 0:
            total_sq = None
            for g in grads_primal:
                if g is not None:
                    s = (g*g).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                total_norm = torch.sqrt(total_sq)
                grad_norm = float(total_norm.detach().cpu())
                if total_norm > grad_clip:
                    scale = (grad_clip / (total_norm + 1e-12))
                    grads_primal = [g*scale if g is not None else None for g in grads_primal]
        else:
            total_sq = None
            for g in grads_primal:
                if g is not None:
                    s = (g*g).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                grad_norm = float(torch.sqrt(total_sq).detach().cpu())

    # ---- Gradient Descent for primal variables ----
    with torch.no_grad():
        for i, key in enumerate(optim_vars.keys()):
            if grads_primal[i] is not None:
                optim_vars[key] -= lr_primal * grads_primal[i]

    # ---- Gradient Ascent for dual variables ----
    with torch.no_grad():
        # The gradient of L wrt lambda is simply the constraint values g(x).
        # Apply smooth clipping to constraint signals before ALM update.
        c = c_cap * torch.tanh(constraints.detach() / c_cap)
        updated_lambdas = lambdas + gamma * c
        
        # Project lambdas to be non-negative
        lambdas.copy_(torch.clamp(updated_lambdas, min=0))

    return optim_vars, lambdas, L.detach(), grad_norm


def adaptive_augmented_lagrange(
    optim_vars,
    lambdas,
    v,
    mu,
    objectives,
    constraints,
    lr_primal,
    alpha=0.9,
    gamma=1e-1,
    eps=1e-8,
    c_cap: float = 5.0,
    grad_clip: float = 1.0,
):
    
    # Detach lambdas to avoid gradients flowing back to them from the primal update
    lambdas_detached = lambdas.detach()
    
    # ---- Construct Lagrangian ----
    L = torch.sum(objectives, dim=1) + torch.sum(lambdas_detached * constraints, dim=1) + torch.sum(mu/2 * constraints**2, dim=1)

    # ---- Compute Gradients of Lagrangian wrt Optim Variables ----
    var_tensors = list(optim_vars.values())

    for var in var_tensors:
        if var.grad is not None:
            var.grad.zero_()

    grads_primal = torch.autograd.grad(
        outputs=L.sum(),
        inputs=var_tensors,
        retain_graph=False,
        create_graph=False,
        allow_unused=True
    )

    # Simple gradient clipping by global norm
    with torch.no_grad():
        grad_norm = 0.0
        if grad_clip is not None and grad_clip > 0:
            total_sq = None
            for g in grads_primal:
                if g is not None:
                    s = (g*g).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                total_norm = torch.sqrt(total_sq)
                grad_norm = float(total_norm.detach().cpu())
                if total_norm > grad_clip:
                    scale = (grad_clip / (total_norm + 1e-12))
                    grads_primal = [g*scale if g is not None else None for g in grads_primal]
        else:
            total_sq = None
            for g in grads_primal:
                if g is not None:
                    s = (g*g).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                grad_norm = float(torch.sqrt(total_sq).detach().cpu())

    # ---- Gradient Descent for primal variables ----
    with torch.no_grad():
        for i, key in enumerate(optim_vars.keys()):
            if grads_primal[i] is not None:
                optim_vars[key] -= lr_primal * grads_primal[i]

    # ---- Update v, mu, and lambda ----
    with torch.no_grad():

        c = c_cap * torch.tanh(constraints.detach() / c_cap)
        c2 = c**2
        v.copy_(alpha*v + (1-alpha)*c2)

        # update mu
        mu_increment = gamma * torch.abs(c) / (torch.sqrt(v) + eps)
        mu.copy_(mu + mu_increment.clamp(min=0.0))    # ensure non‐negative

        # update lambdas
        lambdas.copy_(lambdas + mu * c)

    return optim_vars, lambdas, v, mu, L.detach(), grad_norm


def adam_adaptive_augmented_lagrange(
    optim_vars,
    lambdas,
    v,
    mu,
    objectives,
    constraints,
    optimizer,
    alpha=0.9,
    gamma=1e-1,
    eps=1e-8,
    c_cap: float = 5.0,
    grad_clip: float = 1.0,
):
    
    # Detach lambdas to avoid gradients flowing back to them from the primal update
    lambdas_detached = lambdas.detach()
    
    # ---- Construct Lagrangian ----
    L = torch.sum(objectives, dim=1) + torch.sum(lambdas_detached * constraints, dim=1) + torch.sum(mu/2 * constraints**2, dim=1)

    # ---- Compute Gradients of Lagrangian wrt Optim Variables ----
    grad_norm = 0.0
    for i in range(L.shape[0]):
        optimizer.zero_grad()
        L[i].backward(retain_graph=True)
        # Simple gradient clipping on parameter grads
        if grad_clip is not None and grad_clip > 0:
            # compute norm across all params' grads
            total_sq = None
            for p in optimizer.params:
                if p.grad is not None:
                    s = (p.grad*p.grad).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                total_norm = torch.sqrt(total_sq)
                grad_norm = float(total_norm.detach().cpu())
                if total_norm > grad_clip:
                    scale = (grad_clip / (total_norm + 1e-12))
                    for p in optimizer.params:
                        if p.grad is not None:
                            p.grad.mul_(scale)
        else:
            total_sq = None
            for p in optimizer.params:
                if p.grad is not None:
                    s = (p.grad*p.grad).sum()
                    total_sq = s if total_sq is None else total_sq + s
            if total_sq is not None:
                grad_norm = float(torch.sqrt(total_sq).detach().cpu())
        optimizer.step()

    # ---- Update v, mu, and lambda ----
    with torch.no_grad():

        c = c_cap * torch.tanh(constraints.detach() / c_cap)
        c2 = c**2
        v.copy_(alpha*v + (1-alpha)*c2)

        # update mu
        mu_increment = gamma * torch.abs(c) / (torch.sqrt(v) + eps)
        mu.copy_(mu + mu_increment.clamp(min=0.0))    # ensure non‐negative

        # update lambdas
        lambdas.copy_(lambdas + mu * c)

    return optim_vars, lambdas, v, mu, L.detach(), grad_norm


class BatchedAdam:
    def __init__(self, params, lr=1e-3, betas=(0.9,0.999), eps=1e-8):
        self.params = list(params)
        self.lr, (self.beta1, self.beta2), self.eps = lr, betas, eps
        # torch-style param_groups, but step() only reads self.lr
        self.param_groups = [{
            'params': self.params,
            'lr':   self.lr,
            'betas':(self.beta1, self.beta2),
            'eps':  self.eps,
        }]
        self.t = 0
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            g = p.grad
            m, v = self.m[i], self.v[i]
            m.mul_(self.beta1).add_(g, alpha=1 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            p.data.addcdiv_(m_hat, v_hat.sqrt().add(self.eps), value=-self.lr)

def create_primal_optimizer(optim_vars, lr=1e-3, betas=(0.9,0.999), eps=1e-8):
    return BatchedAdam(optim_vars.values(), lr=lr, betas=betas, eps=eps)