import torch, torch.nn.functional as F
from models.text_res.model import TwoTower

m = TwoTower(d=16, hidden=32)
x = F.normalize(torch.randn(8, 16), dim=-1).half().float()     # fp16 round trip, like the cache
for net in (m.query_net, m.entity_net):
    assert torch.equal(net.net(x), torch.zeros_like(x))        # residual branch is exactly zero
    assert torch.equal(net(x), F.normalize(x, dim=-1))         # so the output is just normalize(x)
print("ok")