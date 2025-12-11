def stateless_init_process_group(master_address, master_port, rank, world_size, device):
    """
    vLLM provides `StatelessProcessGroup` to create a process group
    without considering the global process group in torch.distributed.
    It is recommended to create `StatelessProcessGroup`, and then initialize
    the data-plane communication (NCCL) between external (train processes)
    and vLLM workers.
    """
    from vllm_ascend.distributed.device_communicators.pyhccl import PyHcclCommunicator
    from vllm.distributed.utils import StatelessProcessGroup

    pg = StatelessProcessGroup.create(host=master_address, port=master_port, rank=rank, world_size=world_size)
    pynccl = PyHcclCommunicator(pg, device=device)
    return pynccl

class WorkerWrap:
    def init_process_group(
        self, master_address, master_port, rank_offset, world_size, group_name, backend="hccl", use_ray=False
    ):
        """Init torch process group for model weights update"""
        import torch
        assert torch.distributed.is_initialized(), f"default torch process group must be initialized"
        assert group_name != "", f"group name must not be empty"

        rank = torch.distributed.get_rank() + rank_offset
        self._model_update_with_ray = use_ray
        if use_ray:
            import ray.util.collective as collective

            collective.init_collective_group(world_size=world_size, rank=rank, backend=backend, group_name=group_name)
            self._model_update_group = group_name
        else:
            self._model_update_group = stateless_init_process_group(
                master_address,
                master_port,
                rank,
                world_size,
                self.device,
            )
        print(
            f"init_process_group: master_address={master_address}, master_port={master_port}, ",
            f"rank={rank}, world_size={world_size}, group_name={group_name}",
        )

    def update_weight_npu_ipc(self, data):
        import base64
        from multiprocessing.reduction import ForkingPickler
        import torch
        def _construct(item):
            func, args = item
            args = list(args)
            args[6] = torch.npu.current_device()
            return func(*args)

        serialized_data = data["serialized_named_tensors"]
        if isinstance(serialized_data, list):
            serialized_data = serialized_data[self.local_rank]
        weights = ForkingPickler.loads(base64.b64decode(serialized_data))
        weights = [(k, _construct(v)) for k, v in weights]
        torch.npu.synchronize()
        self.model_runner.model.load_weights(weights=weights)
        del weights
        torch.npu.synchronize()

    def get_worker_pids(self):
        # import torch_npu
        # current_pid = torch_npu._C._get_ipc_pid()
        import os
        current_pid = os.getpid()
        return current_pid