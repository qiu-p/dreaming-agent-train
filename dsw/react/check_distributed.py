"""Verify two real H20 workers and NCCL communication without training."""
from pathlib import Path
import sys,os,ray
ROOT=Path(__file__).resolve().parent
@ray.remote(num_gpus=1,num_cpus=2)
class Worker:
    def test(self, rank, store):
        import torch,torch.distributed as dist,datetime
        from verl.workers.engine.fsdp.transformer_impl import FSDPEngine
        from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer
        import vllm
        assert torch.cuda.device_count()==1
        torch.cuda.set_device(0)
        dist.init_process_group('nccl',rank=rank,world_size=2,init_method=store,timeout=datetime.timedelta(seconds=90))
        try:
            a=torch.tensor([rank+1.],device='cuda:0')
            dist.all_reduce(a)
            assert a.item()==3.
            return dict(gpu_id=os.environ['CUDA_VISIBLE_DEVICES'],device=torch.cuda.get_device_name(0),sum=a.item(),vllm=vllm.__version__,python=sys.executable)
        finally:dist.destroy_process_group()
if __name__=='__main__':
    import uuid
    assert not os.getenv('RAY_ADDRESS')
    ray.init(address='local',num_cpus=8,num_gpus=2,include_dashboard=False,object_store_memory=1024**3,runtime_env={'py_executable':sys.executable})
    try:
        w=[Worker.remote() for _ in range(2)]
        store=(ROOT/('nccl-'+uuid.uuid4().hex)).as_uri()
        result=ray.get([a.test.remote(i,store) for i,a in enumerate(w)],timeout=210)
        assert result[0]['gpu_id']!=result[1]['gpu_id']
        print('RAY_NCCL_OK',result,flush=True)
    finally:ray.shutdown()

