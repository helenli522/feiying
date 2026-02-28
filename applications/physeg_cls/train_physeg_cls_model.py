import argparse
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(os.path.dirname(BASE_DIR))
sys.path.append(ROOT_DIR)

from physeg.apps import setup
from physeg.apps.utils import dump_config, parse_unknown_args
from physeg.cls_model_zoo import create_physeg_cls_model
from physeg.clscore.data_provider import ImageNetDataProvider
from physeg.clscore.trainer import ClsRunConfig, ClsTrainer
from physeg.models.nn.drop import apply_drop_func

parser = argparse.ArgumentParser()
parser.add_argument("config", metavar="FILE", help="config file")
parser.add_argument("--path", type=str, metavar="DIR", help="run directory")
parser.add_argument("--gpu", type=str, default=None)                                      
parser.add_argument("--manual_seed", type=int, default=0)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--amp", type=str, choices=["fp32", "fp16", "bf16"], default="fp32")

                
parser.add_argument("--rand_init", type=str, default="trunc_normal@0.02")
parser.add_argument("--last_gamma", type=float, default=0)

parser.add_argument("--auto_restart_thresh", type=float, default=1.0)
parser.add_argument("--save_freq", type=int, default=1)


def main():
                
    args, opt = parser.parse_known_args()
    opt = parse_unknown_args(opt)

                                        
    setup.setup_dist_env(args.gpu)

                                                    
    os.makedirs(args.path, exist_ok=True)
    dump_config(args.__dict__, os.path.join(args.path, "args.yaml"))

                       
    setup.setup_seed(args.manual_seed, args.resume)

                      
    config = setup.setup_exp_config(args.config, recursive=True, opt_args=opt)

                     
    setup.save_exp_config(config, args.path)

                         
    data_provider = setup.setup_data_provider(config, [ImageNetDataProvider], is_distributed=True)

                      
    run_config = setup.setup_run_config(config, ClsRunConfig)

                 
    model = create_physeg_cls_model(config["net_config"]["name"], False, dropout=config["net_config"]["dropout"])
    apply_drop_func(model.backbone.stages, config["backbone_drop"])

                   
    trainer = ClsTrainer(
        path=args.path,
        model=model,
        data_provider=data_provider,
        auto_restart_thresh=args.auto_restart_thresh,
    )
                    
    setup.init_model(
        trainer.network,
        rand_init=args.rand_init,
        last_gamma=args.last_gamma,
    )

                       
    trainer.prep_for_training(run_config, config["ema_decay"], args.amp)

            
    if args.resume:
        trainer.load_model()
        trainer.data_provider = setup.setup_data_provider(config, [ImageNetDataProvider], is_distributed=True)
    else:
        trainer.sync_model()

                     
    trainer.train(save_freq=args.save_freq)


if __name__ == "__main__":
    main()
