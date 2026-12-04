"""보조 머리가 없는 체크포인트에 학습 설정의 보조 머리(처음 가중치)를 붙여 저장한다. 정책·가치 머리와
몸통은 그대로라 자가 대국은 원래 체크포인트와 같다. 측정용."""
import sys
from pathlib import Path
import torch
from ai.checkpoint import load_network
from ai.resnet import ResNet
from scripts.shared.setups import SETUPS, with_method

source, target = Path(sys.argv[1]), Path(sys.argv[2])
setup = with_method(SETUPS["middle-gungi"], "gumbel")
game = setup.game
old = load_network(game, source)
torch.manual_seed(0)
new = ResNet(game.tensor_shape, game.action_space_size, old.config if hasattr(old, "config") else None, setup.training.auxiliary_heads)
missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
assert not unexpected, unexpected
print("새로 붙인 머리:", sorted({k.split(".")[0] for k in missing}))
target.parent.mkdir(parents=True, exist_ok=True)
torch.save(new.state_dict(), target)
