from argparse import Namespace
from typing import Any, Dict, List, Union

import os
import time
import requests
import threading
import uvicorn

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

import vllm
from vllm.entrypoints.logger import RequestLogger
from vllm.entrypoints.openai.serving_chat import OpenAIServingChat
from vllm.entrypoints.openai.serving_models import BaseModelPath, OpenAIServingModels
from vllm.entrypoints.openai.protocol import ChatCompletionRequest, ChatCompletionResponse, ErrorResponse

from xtuner.v1.ray.config import RolloutConfig
from xtuner.v1.ray.accelerator import AutoAcceleratorWorkers

from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse, StreamingResponse

from .worker import RolloutWorker
from xtuner.v1.data_proto.rl_data import RLRolloutResponseItem

@ray.remote
class vllm_server_wrapper():
    def __init__(self, server_name_space):
        server_name_space = vars(server_name_space)
        server_args = server_name_space.get("args", {})
        env = server_name_space.get("env", {})
        for k, v in env.items():
            os.environ[k] = str(v)
        engine_args = vllm.AsyncEngineArgs(**server_args)
        self.llm = vllm.AsyncLLMEngine.from_engine_args(engine_args)

        model_config = self.llm.model_config
        BASE_MODEL_PATHS = [BaseModelPath(name=server_args["model"], model_path=server_args["model"])]
        models = OpenAIServingModels(self.llm, model_config, BASE_MODEL_PATHS)
        self.openai_serving_chat = OpenAIServingChat(
            self.llm,
            model_config,
            models,
            "assistant",
            request_logger=None,#RequestLogger(max_log_len=4096),
            chat_template=None,
            chat_template_content_format="auto"
        )

    async def health(self):
        try:
            result = await self.llm.is_sleeping()
            return Response(status_code=200)
        except Exception as e:
            return Response(status_code=500)

    async def generate(self, request_json):
        request = ChatCompletionRequest(**request_json)
        generator = await self.openai_serving_chat.create_chat_completion(request)
        if isinstance(generator, ErrorResponse):
            return JSONResponse(content=generator.model_dump(), status_code=generator.code)
        if request.stream:
            return StreamingResponse(content=generator, media_type="text/event-stream")
        else:
            assert isinstance(generator, ChatCompletionResponse)
            return JSONResponse(content=generator.model_dump())
    
    async def update_weights(self, data):
        await self.llm.collective_rpc("update_weight_npu_ipc", args=(data,))

    def actor_health(self):
        return Response(status_code=200)

    async def sleep(self, level):
        await self.llm.sleep(level)

    async def wake_up(self, tags):
        await self.llm.wake_up(tags)

    async def reset_prefix_cache(self):
        await self.llm.reset_prefix_cache()

    async def get_worker_pids(self):
        return await self.llm.collective_rpc("get_worker_pids")


@ray.remote
class vLLMWorker(RolloutWorker):
    def __init__(
        self,
        config: RolloutConfig,
        rank: int,
        master_addr: str,
        master_port: int,
        world_size: int,
        accelerator: str = "GPU",
    ):
        super().__init__(config, rank, master_addr, master_port, world_size, accelerator)
        self.router_func = ""
        self.endpoints["health_generate"] = "health"
        self.endpoints["generate"] = "v1/chat/completions"
        self.endpoints["output_ids"] = "output_ids"
        self.endpoints["response"] = "text"
        self.endpoints["sleep"] = "sleep"
        self.endpoints["wake_up"] = "wake_up"
        self.endpoints['models'] = "models"
        self.endpoints['update_weights'] = "update_weights"
        self.api_keys = self.config.api_key

    def launch_server(self):
        """Launch the inference server as a separate process or Ray task.

        It waits for the server to become healthy before returning.

        Raises:
            TimeoutError: If the server fails to start within the specified
                timeout.
            Exception: If the server task terminates unexpectedly.
        """
        server_configs = self._transform_rollout_config_to_server_configs()
        timeout = 3600.0  # Increased timeout to 5 minutes for downloading large models
        start_time = time.perf_counter()
        last_log_time = start_time
        headers = {
            "Content-Type": "application/json; charset=utf-8"
        }

        self.logger.info(f"launch server task on server_url: {self.server_url}")

        # launch the server as ray task
        # so that the lmdeploy backend could get externl pg
        current_pg = ray.util.get_current_placement_group()
        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=current_pg,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=self.engine_bundle_idxs[0],
        )
        assert ray.is_initialized()
        self.server_task = (
            vllm_server_wrapper.options(
                scheduling_strategy=scheduling_strategy,
                **AutoAcceleratorWorkers.get_pg_options(current_pg),
            ).remote(server_configs)
        )

        app = FastAPI()
        #app.uvicorn_pid = None
        
        @app.get("/health")
        async def health():
            return await self.server_task.health.remote()
        
        @app.post("/v1/chat/completions")
        async def generate(raw_request: Request):
            request_json = await raw_request.json()
            if "top_logprobs" in request_json:
                request_json["logprobs"] = True
            result = await self.server_task.generate.remote(request_json)
            return {"response": result}

        @app.get("/models")
        async def models():
            pids = await self.server_task.get_worker_pids.remote()
            response_data = {"data": [{"workers_pids":pids}]}
            return JSONResponse(content=response_data)

        @app.post("/sleep")
        async def sleep(request: Request):
            data = await request.json()
            level = data.get("level", 1)
            result = await self.server_task.sleep.remote(level)
            return result

        @app.post("/wake_up")
        async def wake_up(request: Request):
            data = await request.json()
            tags = data.get("tags", None)
            result = await self.server_task.wake_up.remote(tags)
            return result
        
        @app.post("/reset_prefix_cache")
        async def reset_prefix_cache(request: Request):
            result = await self.server_task.reset_prefix_cache.remote()
            return result

        @app.post("/update_weights")
        async def update_weights(request: Request):
            data = await request.json()
            result = await self.server_task.update_weights.remote(data)
            return result

        config = uvicorn.Config(app, host=self.host, port=self.server_port)
        server = uvicorn.Server(config)
        server_thread = threading.Thread(target=server.run, daemon=True)
        server_thread.start()

        with requests.Session() as session:
            while time.perf_counter() - start_time < timeout:
                try:
                    response = session.get(
                        f"{self.server_url}/{self.endpoints['health_generate']}", headers=headers
                    )
                    if response.status_code == 200:
                        return
                except requests.RequestException:
                    pass

                try:
                    health_ref = self.server_task.actor_health.remote()
                    ray.get(health_ref, timeout=0.1)
                except ray.exceptions.GetTimeoutError:
                    pass
                except Exception as e:
                    raise Exception(f"{e}; Server task terminated unexpectedly.")

                current_time = time.perf_counter()
                if current_time - last_log_time >= 15:
                    self.logger.info(
                        f"Still waiting for server to start... Elapsed time: {current_time - start_time:.2f}s"
                    )
                    last_log_time = current_time
            ray.cancel(self.server_task)

    async def _create_request(
        self,
        url: str,
        prompt: Union[str, List[Dict[str, Any]]] | None,
        input_ids: List[int] | None,
        tools: List,  # reserved for agent tool use
        tool_choice: str,  # reserved for agent tool use
        sample_params: dict,
        extra_params: dict,
    ):
        stream = extra_params["stream"]
        headers = {
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.config.model_path,
            "messages": prompt,
            "stream": stream,
        }
        vllm_sample_params = self._transform_sample_params(sample_params, extra_params)
        payload.update(vllm_sample_params)
        req = self.client.build_request(
            "POST",
            url,
            headers=headers,
            json=payload,
        )
        r = await self.client.send(req, stream=stream)
        r.raise_for_status()
        return r

    def _transform_sample_params(self, sample_params: Dict, extra_params: Dict = {}):
        import copy
        vllm_sample_params = copy.deepcopy(sample_params)
        if extra_params:
            vllm_sample_params.update(extra_params)
        if "stops" in vllm_sample_params:
            vllm_sample_params["stop"] = vllm_sample_params.pop("stops")
        if "no_stop_trim" in vllm_sample_params:
            vllm_sample_params["include_stop_str_in_output"] = vllm_sample_params.pop("no_stop_trim")
        if "top_logprobs"in vllm_sample_params and "return_logprob" in vllm_sample_params:
            vllm_sample_params.pop("return_logprob")
        return vllm_sample_params

    def get_logprobs(self, input_ids, sampling_params):
        pass

    def generate(self, input_ids, sampling_params):
        pass

    def sleep(self, level=1):
        url = f"{self.server_url}/{self.endpoints['sleep']}"
        headers = {"Content-Type": "application/json"}
        data = {"level": level}
        response = requests.post(url, headers=headers, json=data)
        assert response.status_code == 200, response.status_code
        return response.json()

    def wake_up(self, tags: List[str] | None = None):
        url = f"{self.server_url}/{self.endpoints['wake_up']}"
        headers = {"Content-Type": "application/json"}
        data = {"tags": tags}
        response = requests.post(url, headers=headers, json=data)
        assert response.status_code == 200, response.status_code
        return response.json()

    def onload_weights(self):
        """Onloads the model weights by waking up the model."""
        return self.wake_up(tags=["weights"])

    def onload_kvcache(self):
        """Onloads the KV cache by waking up the model."""
        return self.wake_up(tags=["kv_cache"])

    def pause_generation(self):
        pass

    def continue_generation(self):
        pass

    def update_weights(self, ipc_handles):
        # todo
        raise False

    def offload(self):
        """Offloads the model weights and KV cache."""
        return self.sleep(level=2)

    def reset_prefix_cache(self, tags: List[str] | None = None):
        url = f"{self.server_url}/{self.endpoints['reset_prefix_cache']}"
        headers = {"Content-Type": "application/json"}
        data = {"tags": tags}
        response = requests.post(url, headers=headers, json=data)
        assert response.status_code == 200, response.status_code
        return response.json()

    def _transform_rollout_config_to_server_configs(self) -> Namespace:
        # use vllm FlexibleArgumentParser to parse the config
        # and return the args as the default server config
        args = {}
        args["model"] = self.config.model_path
        args["tensor_parallel_size"] = self.config.tensor_parallel_size
        if self.config.expert_parallel_size > 1:
            args["tensor_parallel_size"] = self.config.expert_parallel_size
            args["enable_expert_parallel"] = True
        args["distributed_executor_backend"] = "ray"
        #args["enforce_eager"] = True
        args["enable_sleep_mode"] = True
        args["worker_extension_cls"] = "xtuner.v1.ray.rollout.vllm_worker_wrap.WorkerWrap"
        args["enable_log_requests"] = False
        args["disable_log_stats"] = True
        args["compilation_config"] ={"cudagraph_capture_sizes": [256,128,64,32,8,1]}
        env={
            "TASK_QUEUE_ENABLE":"0",
            "CPU_AFFINITY_CONF":"2",
            "VLLM_USE_V1":"1",
            "VLLM_RAY_PER_WORKER_GPUS": 0.1,
            "VLLM_RAY_BUNDLE_INDICES": ",".join(map(str, self.engine_bundle_idxs))
            }
        return Namespace(args=args, env=env)

    async def _handle_stream_response(self, uid, sample_params, response) -> RLRolloutResponseItem:
        raise NotImplementedError

    async def _handle_non_stream_response(self, uid, sample_params, response) -> RLRolloutResponseItem:
        import json
        response = json.loads(response.json()['response']['body'])['choices'][0]
        if "logprobs" in response:
            last_token_ids = response['token_ids']
            last_logprobs = [item['logprob'] for item in response['logprobs']['content']]
            assert len(last_token_ids) == len(last_logprobs)
            assert len(last_token_ids) <= sample_params['max_tokens'], (
                f"生成长度超过限制，生成长度 {len(last_token_ids)}，限制 {sample_params['max_tokens']}"
            )
        last_trajectory = response['message']['content']
        finish_reason = response['finish_reason']
        rollout_response = RLRolloutResponseItem(
            response=last_trajectory,
            response_ids=last_token_ids if len(last_token_ids) > 0 else None,
            num_return_tokens=len(last_token_ids) if len(last_token_ids) > 0 else None,
            finish_reason=finish_reason,
            logprobs=last_logprobs,
        )
        return rollout_response