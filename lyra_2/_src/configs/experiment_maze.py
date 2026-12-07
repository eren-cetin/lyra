"""Memory-Maze model and dataloader groups for Lyra 2.0.

Auto-imported by ``make_config()`` (``import_all_modules_from_package``). Registers:
  * model: ``ddp_maze_lyra2_spatial`` (``MazeLyra2Model`` under DDP);
  * data: ``maze_streaming_train`` / ``maze_streaming_val`` (LazyCall nodes, built at
    ``instantiate`` time).

The experiments that use them live in ``experiment_maze_from_bidir.py``, which overrides the
dataset roots below.
"""

from pathlib import Path

from hydra.core.config_store import ConfigStore

from lyra_2._ext.imaginaire.lazy_config import LazyCall as L
from lyra_2._src.datasets.maze_streaming import MazeLyraDataset, build_maze_dataloader
from lyra_2._src.models.lyra2_model import Lyra2T2VConfig
from lyra_2._src.models.maze_lyra2_model import MazeLyra2Model

cs = ConfigStore.instance()

# Default roots under the main SMART repo (this fork sits at <repo>/src/external/lyra).
_REPO = Path(__file__).resolve().parents[3].parents[2]
_MAZE_TRAIN_ROOT = str(_REPO / "data" / "memory-maze-15x15" / "train")
_MAZE_EVAL_ROOT = str(_REPO / "data" / "memory-maze-15x15" / "eval")


DDP_MAZE_LYRA2_SPATIAL = dict(
    trainer=dict(distributed_parallelism="ddp"),
    model=L(MazeLyra2Model)(
        config=Lyra2T2VConfig(state_t=20),
        _recursive_=False,
    ),
)


def register_maze_model():
    cs.store(group="model", package="_global_", name="ddp_maze_lyra2_spatial", node=DDP_MAZE_LYRA2_SPATIAL)


def register_maze_dataloaders():
    train_node = L(build_maze_dataloader)(
        dataset=L(MazeLyraDataset)(
            roots=[_MAZE_TRAIN_ROOT],
            num_frames=401,
            stage="train",
            resampled=True,
        ),
        batch_size=8,  # per rank; the experiments override it
        num_workers=4,
        prefetch_factor=2,
    )
    val_node = L(build_maze_dataloader)(
        dataset=L(MazeLyraDataset)(
            roots=[_MAZE_EVAL_ROOT],
            num_frames=401,
            stage="eval",
            resampled=False,
        ),
        batch_size=1,
        num_workers=2,
        prefetch_factor=2,
    )
    cs.store(group="data_train", package="dataloader_train", name="maze_streaming_train", node=train_node)
    cs.store(group="data_val", package="dataloader_val", name="maze_streaming_val", node=val_node)


register_maze_model()
register_maze_dataloaders()
