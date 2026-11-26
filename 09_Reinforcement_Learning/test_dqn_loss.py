"""Task 6: check the DQN loss on a batch whose targets are known by hand.
gamma = 0.95. Target net outputs [2,0,0,0,0] for every input -> max next value = 2.
Online net outputs Q(.,a) = [0.4, 1.0, -0.5, 0, 0] for every input, so the *recorded
action* decides which entry is compared with the target."""
import torch
from dqn import QNet, dqn_loss

on, tg = QNet(), QNet()
for net, bias in ((on, [0.4, 1.0, -0.5, 0.0, 0.0]), (tg, [2.0, 0.0, 0.0, 0.0, 0.0])):
    with torch.no_grad():
        net.net[-1].weight.zero_(); net.net[-1].bias.copy_(torch.tensor(bias))

s = torch.zeros(3, 25); s2 = torch.zeros(3, 25)
a = torch.tensor([0, 1, 2])                   # recorded actions -> Q = 0.4, 1.0, -0.5
r = torch.tensor([1.0, 5.0, 1.0])
d = torch.tensor([0.0, 1.0, 0.0])             # non-terminal, TERMINAL, truncated (d=0)

# hand: y = [1+.95*2, 5, 1+.95*2] = [2.9, 5, 2.9]
#       errors^2 = (0.4-2.9)^2, (1.0-5)^2, (-0.5-2.9)^2 = 6.25, 16, 11.56 ; mean = 11.27
loss = dqn_loss(on, tg, (s, a, r, s2, d))
loss.backward()
ok = abs(loss.item() - 11.27) < 1e-5
print(f"loss = {loss.item():.5f}  (hand 11.27000)  -> {'PASS' if ok else 'FAIL'}")

no_grad_target = all(p.grad is None for p in tg.parameters())
print("no gradient reached the target network ->", "PASS" if no_grad_target else "FAIL")

# gradient flows only into the outputs of the recorded actions (bias grad for a=0,1,2 only)
g = on.net[-1].bias.grad
only_taken = bool((g[[0, 1, 2]] != 0).all() and (g[[3, 4]] == 0).all())
print("online grads only on recorded actions' outputs ->", "PASS" if only_taken else "FAIL", g.tolist())

# truncated must differ from terminal: same r=1, d=0 vs d=1
l_trunc = dqn_loss(on, tg, (s[:1], a[:1], r[:1], s2[:1], torch.tensor([0.0]))).item()
l_term = dqn_loss(on, tg, (s[:1], a[:1], r[:1], s2[:1], torch.tensor([1.0]))).item()
ok2 = abs(l_trunc - 6.25) < 1e-5 and abs(l_term - 0.36) < 1e-5     # (0.4-2.9)^2 vs (0.4-1)^2
print(f"truncated loss {l_trunc:.2f} (hand 6.25) vs terminal loss {l_term:.2f} (hand 0.36) ->",
      "PASS" if ok2 else "FAIL")
raise SystemExit(0 if (ok and no_grad_target and only_taken and ok2) else 1)
