"""한 세대의 자가 대국을 작업자 프로세스 여러 개에 나눠 CPU 코어를 쓴다.

작업자 안에서는 한 프로세스일 때와 같이 판을 함께 두며 평가를 묶고(`ai.batched`), 답을 기억하고,
CUDA 에서는 평가를 기록해 재생한다. 대국마다의 시드와 시작 국면은 부르는 쪽이 먼저 정하므로 어느
작업자가 두든 같은 대국이 나온다 (ADR-0008). 결과는 대국 순서로 돌려준다.

대국은 끝나는 대로 다음 대국을 가져가게 나눈다. 긴 대국 하나가 한 작업자를 붙들어도 나머지가
남은 대국을 둔다.

작업자는 `spawn` 으로 띄운다(Windows 의 유일한 방식). 게임·신경망·설정은 띄울 때 한 번, 가중치는
세대마다 보낸다. 그래서 게임과 시작 국면, 신경망의 클래스는 pickle 로 보낼 수 있어야 한다.
"""

from __future__ import annotations

import contextlib
import copy
import multiprocessing
import traceback
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from multiprocessing.connection import wait
from typing import TYPE_CHECKING, Any, Generic

import torch

from ai.batched import EvaluationCache
from ai.graphed import GraphedNetwork
from ai.network import Autocast, Network, low_precision, prepare_precision
from ai.self_play import SelfPlayer, SelfPlayResult, play_self_play_episodes
from games.base import Game, MoveT, PositionT

if TYPE_CHECKING:
    from ai.training import TrainingConfig

# 작업자마다의 torch 스레드 수. 작업자끼리 코어를 두고 다투지 않게 고정한다.
WORKER_THREADS = 1
# 닫을 때 작업자가 스스로 끝나기를 기다리는 시간(초). 넘으면 강제로 끝낸다.
_CLOSE_TIMEOUT = 10.0


@dataclass(frozen=True, slots=True)
class EvaluationStats:
    """한 세대의 자가 대국이 신경망에 물은 것. 작업자들의 것을 더한 값이다."""

    # 탐색이 평가를 물은 판의 수. 답 기억이 답한 것을 포함한다. 작업자 수와 상관없다.
    asked: int
    # 신경망이 실제로 평가한 판의 수. 답 기억은 작업자마다 따로라 작업자 수에 따라 달라진다.
    evaluated: int
    # 신경망 호출 수. `evaluated / calls` 가 평균 묶음 크기다.
    calls: int

    def __add__(self, other: EvaluationStats) -> EvaluationStats:
        return EvaluationStats(
            self.asked + other.asked, self.evaluated + other.evaluated, self.calls + other.calls
        )


class _Counted:
    """신경망 호출과 평가한 판을 센다."""

    def __init__(self, network: Network) -> None:
        self._network = network
        self.calls = 0
        self.boards = 0

    def __call__(self, boards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.calls += 1
        self.boards += len(boards)
        return self._network(boards)


def play_generation(
    game: Game[PositionT, MoveT],
    network: torch.nn.Module,
    config: TrainingConfig,
    games: Iterable[tuple[int, PositionT | None]],
    device: torch.device | str,
    player: SelfPlayer = play_self_play_episodes,
) -> tuple[list[SelfPlayResult[PositionT, MoveT]], EvaluationStats]:
    """이 프로세스에서 `player` 로 `games` 를 모두 둔다. `network` 는 `device` 에 있고 평가 모드다.

    답 기억과 CUDA graph 는 가중치가 그대로인 이 호출 안에서만 쓴다.
    """
    evaluator: Network = network
    if low_precision(config.precision, device):
        prepare_precision(network, config.precision, device)
        evaluator = Autocast(network)
    if config.cuda_graph and torch.device(device).type == "cuda":
        evaluator = GraphedNetwork(evaluator, game.tensor_shape, config.parallel_games, device)
    counted = _Counted(evaluator)
    cache = EvaluationCache(config.evaluation_cache) if config.evaluation_cache else None
    results = player(
        game,
        counted,
        config.self_play,
        games,
        parallel=config.parallel_games,
        device=device,
        cache=cache,
        extras=config.sample_extras,
    )
    asked = counted.boards if cache is None else cache.asked
    return results, EvaluationStats(asked, counted.boards, counted.calls)


def _cpu_state(network: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu() for name, tensor in network.state_dict().items()}


class SelfPlayWorkers(Generic[PositionT, MoveT]):
    """자가 대국을 두는 작업자들. `with` 로 쓰고, 나오면 작업자를 모두 닫는다.

    `config.self_play_workers` 가 1 이면 프로세스를 띄우지 않고 이 프로세스에서 둔다. 평가 장치는
    `config.self_play_device`, 없으면 `network` 가 있는 `device` 다. `player` 는 자가 대국을 두는
    쪽이고 `config.self_play_engine` 에 맞는 것을 부르는 쪽이 고른다. 없으면 Python 이다.
    """

    def __init__(
        self,
        game: Game[PositionT, MoveT],
        network: torch.nn.Module,
        config: TrainingConfig,
        *,
        device: torch.device | str = "cpu",
        player: SelfPlayer | None = None,
    ) -> None:
        if player is None and config.self_play_engine != "python":
            raise ValueError(f"자가 대국을 둘 쪽을 넘겨야 한다: {config.self_play_engine}")
        self._player = player or play_self_play_episodes
        self._game = game
        self._network = network
        self._config = config
        self._device = torch.device(device)
        self._evaluation_device = torch.device(config.self_play_device or device)
        self._processes: list[Any] = []
        # Windows 에서는 `PipeConnection` 이라 `Connection` 으로 적지 않는다.
        self._connections: list[Any] = []
        # 세대를 두는 중에 멈추면 작업자가 끝나기를 기다리지 않는다. 멈춘 세대의 대국이 큐와
        # 작업자에 남으므로 다시 두지 않는다.
        self._playing = False
        self._tasks: Any = None
        self._closed = False
        # 한 프로세스에서 다른 장치로 평가할 때 쓰는 복사본.
        self._local: torch.nn.Module | None = None
        if config.self_play_workers == 1:
            if self._evaluation_device != self._device:
                self._local = copy.deepcopy(network).to(self._evaluation_device).eval()
            return
        context = multiprocessing.get_context("spawn")
        self._tasks = context.Queue()
        template = copy.deepcopy(network).cpu()
        try:
            for _ in range(config.self_play_workers):
                mine, theirs = context.Pipe()
                process = context.Process(
                    target=_work,
                    args=(
                        theirs,
                        self._tasks,
                        game,
                        template,
                        config,
                        str(self._evaluation_device),
                        self._player,
                    ),
                    daemon=True,
                )
                process.start()
                theirs.close()
                self._processes.append(process)
                self._connections.append(mine)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> SelfPlayWorkers[PositionT, MoveT]:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def play(
        self, games: Sequence[tuple[int, PositionT | None]]
    ) -> tuple[list[SelfPlayResult[PositionT, MoveT]], EvaluationStats]:
        """`network` 의 지금 가중치로 `games` 의 `(시드, 시작 국면)` 마다 한 판씩 둔다. 결과는
        `games` 의 순서다. 작업자가 예외를 내면 그 예외가, 그냥 끝나면 `RuntimeError` 가 난다.
        예외가 난 뒤에는 다시 부를 수 없다 — 닫는다."""
        if self._closed:
            raise RuntimeError("닫힌 작업자다")
        if not self._processes:
            network = self._network
            if self._local is not None:
                self._local.load_state_dict(self._network.state_dict())
                network = self._local
            return play_generation(
                self._game, network, self._config, games, self._evaluation_device, self._player
            )

        if self._playing:
            raise RuntimeError("멈춘 세대가 남은 작업자다. 닫고 새로 만든다")
        self._playing = True
        state = _cpu_state(self._network)
        for connection in self._connections:
            connection.send(state)
        for number, (seed, start) in enumerate(games):
            self._tasks.put((number, seed, start))
        for _ in self._connections:
            self._tasks.put(None)

        results: dict[int, SelfPlayResult[PositionT, MoveT]] = {}
        stats = EvaluationStats(0, 0, 0)
        waiting = dict(zip(self._connections, self._processes, strict=True))
        while waiting:
            sentinels = {process.sentinel: connection for connection, process in waiting.items()}
            for ready in wait([*waiting, *sentinels]):
                connection = sentinels.get(ready, ready)
                if connection not in waiting:
                    continue
                try:
                    answer = connection.recv() if connection.poll() else None
                except (EOFError, OSError):
                    answer = None
                if answer is None:
                    process = waiting[connection]
                    process.join()
                    raise RuntimeError(f"자가 대국 작업자가 끝났다 (종료 코드 {process.exitcode})")
                if isinstance(answer, _Failure):
                    raise answer.error from _RemoteTraceback(answer.trace)
                played, worker_stats = answer
                results.update(played)
                stats += worker_stats
                del waiting[connection]
        self._playing = False
        return [results[number] for number in range(len(games))], stats

    def close(self) -> None:
        """작업자를 모두 끝낸다. 여러 번 불러도 된다."""
        for connection in self._connections:
            with contextlib.suppress(OSError):
                connection.send(None)
        for process in self._processes:
            process.join(0 if self._playing else _CLOSE_TIMEOUT)
            if process.is_alive():
                process.terminate()
                process.join()
        for connection in self._connections:
            connection.close()
        if self._tasks is not None:
            # 보내지 못한 대국이 남아 있어도 기다리지 않는다.
            self._tasks.cancel_join_thread()
            self._tasks.close()
            self._tasks = None
        self._processes = []
        self._connections = []
        self._closed = True


@dataclass(frozen=True)
class _Failure:
    """작업자가 낸 예외와 그 자리의 traceback."""

    error: BaseException
    trace: str


class _RemoteTraceback(Exception):
    def __init__(self, trace: str) -> None:
        super().__init__(trace)

    def __str__(self) -> str:
        return f"\n작업자 프로세스의 traceback:\n{self.args[0]}"


def _work(
    connection: Any,
    tasks: Any,
    game: Game[Any, Any],
    network: torch.nn.Module,
    config: TrainingConfig,
    device: str,
    player: SelfPlayer,
) -> None:
    """작업자 하나. 가중치를 받을 때마다 대국 묶음에서 끝나는 대로 다음 대국을 가져가 둔다."""
    torch.set_num_threads(WORKER_THREADS)
    network.to(device).eval()
    while (state := connection.recv()) is not None:
        try:
            network.load_state_dict(state)
            numbers: list[int] = []
            results, stats = play_generation(
                game, network, config, _pulled(tasks, numbers), device, player
            )
            connection.send((list(zip(numbers, results, strict=True)), stats))
        except BaseException as error:
            trace = traceback.format_exc()
            try:
                connection.send(_Failure(error, trace))
            except Exception:
                connection.send(_Failure(RuntimeError(repr(error)), trace))
            return


def _pulled(tasks: Any, numbers: list[int]) -> Iterator[tuple[int, Any]]:
    """대국 묶음에서 끝을 알리는 `None` 까지 꺼낸다. 꺼낸 대국의 순번을 `numbers` 에 남긴다."""
    while (task := tasks.get()) is not None:
        number, seed, start = task
        numbers.append(number)
        yield seed, start
