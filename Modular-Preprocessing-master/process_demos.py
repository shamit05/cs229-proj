import ray
from ray.util import ActorPool

class ProcessDemos:
    def __init__(self..):
        self.stages :Dict[str,InferenceServer]

@hydra.main(config_path="config", config_name="process_demos_sam2_tapnet")
def main(cfg):
    # 1. find all streaks
    # find_streaks(input_dir=cfg.demo_data_path,output_dir=cfg.streak_root_path)
    streak_finger = hydra.utils.instantiate(cfg.streak_finder)
    # from streak_finder import CenterGraspZoneFinder
    # streak_finger = CenterGraspZoneFinder(gripper_close_width=0.05)
    streak_paths = streak_finger(cfg.demo_data_path)

    # 2. process streaks
    stages = hydra.utils.instantiate(config.stages)
    streak_paths = [glob.glob(streak_root_path + f"streaks_*.mp4")]
    for stage, server_factory in stages.items():
        stages[stage] = ActorPool([server_factory() for _ in range(cfg.num_processes)])


        results = stages[stage].map(demo_paths)
        if np.mean(results) < cfg.success_threshold:
            raise ValueError(f"Stage {stage} failed with mean result {np.mean(results)}")

    # 3. combine streaks




    # RayDepthInferenceServer = ray.remote(DepthInferenceServer).options(num_gpus=0.5)
    # RaySam2InferenceServer = ray.remote(Sam2InferenceServer).options(num_gpus=0.5)
    # RayTapnetInferenceServer = ray.remote(TapnetInferenceServer).options(num_gpus=0.5)
    # num_processes = 8 # yaml 
    # stages = {
    #     'depth': lambda : RayDepthInferenceServer.remote(chunk_size=100),
    #     'sam2': lambda :RaySam2InferenceServer.remote(chunk_size=100),
    #     'tapnet': lambda :RayTapnetInferenceServer.remote(chunk_size=100),
    # }
    # demo_paths = [glob.glob(f"data/demos/demo_*.mp4")]
    # for stage, server_factory in stages.items():
    #     stages[stage] = ActorPool([server_factory() for _ in range(num_processes)])

    #     ActorPool.map(stages[stage], demo_paths)
    logger.set_level(logging.ERROR)



# DepthAnythingInferenceServer(device='cuda',model_name='LiheYoung/depth_anything_vitl14',chunk_size='huy')


    stages = hydra.utils.instantiate(config.stages)
    demo_paths = [glob.glob(f"data/demos/demo_*.mp4")]
    for stage, server_factory in stages.items():
        stages[stage] = ActorPool([server_factory() for _ in range(cfg.num_processes)])


        results = stages[stage].map(demo_paths)
        if np.mean(results) < cfg.success_threshold:
            raise ValueError(f"Stage {stage} failed with mean result {np.mean(results)}")


    
    # sam2_inference_server = RayInferenceServer.remote(chunk_size=100)

    # tapnet_inference_server = RayInferenceServer.remote(chunk_size=100)



if __name__ == "__main__":
    main()
    
