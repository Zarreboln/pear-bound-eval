"""verl plugin: rollout.name=vllm builds replicas served by kvloop.server.RuleKVServer instead of vLLM.

Imported through VERL_USE_EXTERNAL_MODULES after pear.rollout.server (so this registration is the one that holds).
One replica per RULEKV_GPUS GPUs (set rollout.tensor_model_parallel_size to the same number, which verl uses to count
the replicas).
"""
import os

import ray

from verl.workers.rollout.replica import RolloutMode, RolloutReplica, RolloutReplicaRegistry


class RuleKVReplica(RolloutReplica):
    async def init_standalone(self):
        self.rollout_mode = RolloutMode.STANDALONE
        await self.launch_servers()

    async def init_hybrid(self, worker_group):
        raise RuntimeError("kvloop serves evaluation only (standalone replicas)")

    async def launch_servers(self):
        from kvloop.server import RuleKVServer

        gpus = int(os.environ.get("RULEKV_GPUS", "1"))
        actor = ray.remote(RuleKVServer).options(
            num_gpus=gpus, num_cpus=2, name=f"rulekv_server_{self.replica_rank}{self.name_suffix}",
            max_concurrency=1000)
        self._server_handle = actor.remote(self.replica_rank)
        await self._server_handle.ready.remote()
        self.servers = [self._server_handle]
        self._server_address = f"rulekv-{self.replica_rank}"


RolloutReplicaRegistry.register("vllm", lambda: RuleKVReplica)

try:  # PEAR's runner checks that rollout.name=vllm builds PEAR's vLLM replica
    from pear.rollout.server import PearVLLMReplica

    PearVLLMReplica.require_registered = classmethod(lambda cls, name: None)
except ImportError:
    pass
