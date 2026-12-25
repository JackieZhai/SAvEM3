# Copyright by HQ-SAM team
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Train a membrane decoder on frozen SAM features and evaluate it with box prompts."""
import argparse
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F

from modeling import MaskDecoderHQ
from segment_anything_training import sam_model_registry_fast
from utils import misc
from utils.dataloader_isbi_2d_v4 import EpochRecords, create_dataloaders, get_im_gt_name_dict
from utils.loss_mask import loss_masks


def get_args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="work_dirs/hq_sam_h_memproisbi_2d_v4")
    parser.add_argument("--model-type", choices=("vit_h", "vit_l", "vit_b"), default="vit_h")
    parser.add_argument("--checkpoint", default="pretrained_checkpoint/sam_vit_h_4b8939.pth")
    parser.add_argument("--device", default="cuda", help="Training device, e.g. cuda, mps or cpu")
    parser.add_argument("--gpu", type=int, default=0, help="GPU device index")
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--learning-rate', '--learning_rate', default=1e-3, type=float)
    parser.add_argument('--start-epoch', '--start_epoch', default=0, type=int)
    parser.add_argument('--lr-drop-epoch', '--lr_drop_epoch', default=10, type=int)
    parser.add_argument('--max-epoch-num', '--max_epoch_num', default=12, type=int)
    parser.add_argument('--batch-size-train', '--batch_size_train', default=8, type=int)
    parser.add_argument('--batch-size-valid', '--batch_size_valid', default=1, type=int)
    parser.add_argument('--save-every', '--model_save_fre', dest='save_every', default=1, type=int)

    parser.add_argument('--world_size', default=1, type=int, help='Number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--rank', default=0, type=int, help='Distributed process rank')
    parser.add_argument('--local_rank', type=int, help='local rank for dist')
    parser.add_argument('--find_unused_params', action='store_true')
    parser.add_argument('--record-train', type=str, default='./record2d_train.json')
    parser.add_argument('--record-valid', type=str, default='',
                        help='Validation record2d JSON; defaults to --record-train')

    parser.add_argument('--eval', action='store_true')
    parser.add_argument("--restore-model", help="Trained decoder checkpoint for --eval")
    args = parser.parse_args()
    if min(args.batch_size_train, args.batch_size_valid, args.save_every, args.lr_drop_epoch) < 1:
        parser.error("Batch sizes, checkpoint interval and learning rate interval must be positive")
    if args.restore_model and not args.eval:
        parser.error("--restore-model is for evaluation. Supply --eval to load a decoder")
    if args.eval and not args.restore_model:
        parser.error("--eval requires --restore-model")
    if not args.eval and not 0 <= args.start_epoch < args.max_epoch_num:
        parser.error("Choose a nonnegative start epoch below --max-epoch-num")
    return args


def training_device(args):
    """Resolve CUDA, MPS or CPU for this worker."""
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        device = torch.device('cpu')
    if device.type == 'cuda' and device.index is None:
        device = torch.device('cuda', args.gpu)
    return device


def main(train_datasets, valid_datasets, args):

    misc.init_distributed_mode(args)
    print('world size: {}'.format(args.world_size))
    print('rank: {}'.format(args.rank))
    print('local_rank: {}'.format(args.local_rank))
    print("args: " + str(args) + '\n')

    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    split = 10 if os.path.realpath(valid_datasets[0]["path"]) == os.path.realpath(
        train_datasets[0]["path"]) else None
    valid_records = get_im_gt_name_dict(valid_datasets, flag="valid", val_r=split)
    if args.eval:
        valid_dataloaders, _ = create_dataloaders(valid_records, batch_size=args.batch_size_valid)
    else:
        train_records = get_im_gt_name_dict(train_datasets, flag="train", val_r=split)
        train_list_generator = EpochRecords(train_records)
        valid_list_generator = EpochRecords(valid_records, validation=True)

    net = MaskDecoderHQ(args.model_type).to(device=training_device(args))
    if args.distributed:
        net = torch.nn.parallel.DistributedDataParallel(
            net, device_ids=[args.gpu], find_unused_parameters=args.find_unused_params)
    net_without_ddp = net.module if args.distributed else net

    sam = sam_model_registry_fast[args.model_type](checkpoint=args.checkpoint)
    sam.to(device=training_device(args)).eval()
    if not args.eval:
        print("--- define optimizer ---")
        optimizer = torch.optim.Adam(net_without_ddp.parameters(), lr=args.learning_rate)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop_epoch)
        lr_scheduler.last_epoch = args.start_epoch

        train(args, net, sam, optimizer, train_list_generator, valid_list_generator, lr_scheduler)
    else:
        net_without_ddp.load_state_dict(torch.load(args.restore_model, map_location="cpu", weights_only=True))

        evaluate(args, net, sam, valid_dataloaders)


def decoder_inputs(sam, data, masks, training):
    """Reuse the frozen prompt encoder for training prompts and validation boxes."""
    features = [data["embed_c"].to(masks.device), data["embed0_c"].to(masks.device)]
    boxes = misc.masks_to_boxes(masks[:, 0])
    if training:
        # Stack equal numbers of positive points even for small instances.
        k = min(10, int(torch.count_nonzero(masks, dim=(1, 2, 3)).min()))
        points = misc.masks_sample_points(masks[:, 0], k=k) if k else None
        kinds = ("box", "point", "noise_mask") if k else ("box", "noise_mask")
        noisy = misc.masks_noise(F.interpolate(masks, size=(256, 256), mode="bilinear"))

    prompts = []
    for i in range(len(masks)):
        prompt = {"image": features, "original_size": masks.shape[-2:]}
        kind = random.choice(kinds) if training else "box"
        if kind == "box":
            prompt["boxes"] = boxes[i:i + 1]
        elif kind == "point":
            prompt["point_coords"] = points[i:i + 1]
            prompt["point_labels"] = torch.ones((1, k), device=masks.device)
        else:
            prompt["mask_inputs"] = noisy[i:i + 1]
        prompts.append(prompt)

    with torch.no_grad():
        encoded, intermediate = sam(prompts, multimask_output=False)
    return {
        "image_embeddings": torch.cat([item["encoder_embedding"] for item in encoded]),
        "image_pe": [item["image_pe"] for item in encoded],
        "sparse_prompt_embeddings": [item["sparse_embeddings"] for item in encoded],
        "dense_prompt_embeddings": [item["dense_embeddings"] for item in encoded],
        "multimask_output": False,
        "interm_embeddings": intermediate,
    }


def train(args, net, sam, optimizer, train_list_generator, valid_list_generator, lr_scheduler):
    output = Path(args.output)
    if misc.is_main_process():
        output.mkdir(parents=True, exist_ok=True)
    device = training_device(args)
    for epoch in range(args.start_epoch, args.max_epoch_num):
        net.train()
        print("Epoch", epoch, "learning rate", optimizer.param_groups[0]["lr"])
        loader, _ = create_dataloaders(
            train_list_generator.get_list(), batch_size=args.batch_size_train, training=True)
        metric_logger = misc.MetricLogger(delimiter="  ")
        sampler = loader.batch_sampler.sampler
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for data in metric_logger.log_every(loader, 1000):
            gt_c = data["gt_c"].to(device)
            mem_c = data["mem_c"].to(device)
            inputs = decoder_inputs(sam, data, gt_c, training=True)
            masks_hq, mask_mem = net(hq_token_only=True, **inputs)
            loss_mask, loss_dice = loss_masks(masks_hq, gt_c/255.0, len(masks_hq))
            loss_mask_mem, loss_dice_mem = loss_masks(mask_mem, mem_c/255.0, len(masks_hq))
            loss = (loss_mask + loss_dice) + (loss_mask_mem + loss_dice_mem)

            loss_dict = {"loss_mask": loss_mask, "loss_dice":loss_dice,
                         "loss_mask_mem": loss_mask_mem, "loss_dice_mem":loss_dice_mem}

            # reduce losses over all GPUs for logging purposes
            loss_dict_reduced = misc.reduce_dict(loss_dict)
            losses_reduced_scaled = sum(loss_dict_reduced.values())
            loss_value = losses_reduced_scaled.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            metric_logger.update(training_loss=loss_value, **loss_dict_reduced)

        metric_logger.synchronize_between_processes()
        print("Averaged stats:", metric_logger)
        lr_scheduler.step()
        validation, _ = create_dataloaders(
            valid_list_generator.get_list(), batch_size=args.batch_size_valid)
        evaluate(args, net, sam, validation)

        if epoch % args.save_every == 0 or epoch == args.max_epoch_num - 1:
            checkpoint = output / f"epoch_{epoch}.pth"
            state = net.module.state_dict() if hasattr(net, "module") else net.state_dict()
            misc.save_on_master(state, checkpoint)
            print("Saved decoder to", checkpoint)

    if misc.is_main_process():
        # Add the trained heads while preserving the original frozen SAM tensors.
        combined = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        for key, tensor in torch.load(checkpoint, map_location="cpu", weights_only=True).items():
            combined.setdefault("mask_decoder." + key, tensor)
        torch.save(combined, output / f"sam_hq_epoch_{epoch}.pth")


@torch.no_grad()
def evaluate(args, net, sam, valid_dataloaders):
    net.eval()
    device = training_device(args)
    for index, loader in enumerate(valid_dataloaders):
        logger = misc.MetricLogger(delimiter="  ")
        for data in logger.log_every(loader, 1000):
            gt = data["gt_c"].to(device)
            inputs = decoder_inputs(sam, data, gt, training=False)
            _, masks, _ = net(hq_token_only=False, **inputs)
            if masks.shape[-2:] != gt.shape[-2:]:
                masks = F.interpolate(masks, size=gt.shape[-2:], mode="bilinear", align_corners=False)
            gt = gt.to(torch.uint8)
            metrics = {
                f"val_iou_{index}": torch.stack([misc.mask_iou(p, t) for p, t in zip(masks, gt)]).mean(),
                f"val_boundary_iou_{index}": torch.stack(
                    [misc.boundary_iou(t, p) for p, t in zip(masks, gt)]).mean(),
            }
            logger.update(**misc.reduce_dict(metrics))
        logger.synchronize_between_processes()
        print("Averaged stats:", logger)


if __name__ == "__main__":

    args = get_args_parser()
    valid_record = args.record_valid or args.record_train
    record_train = {"name": "record_train", "path": args.record_train}
    record_valid = {"name": "record_valid", "path": valid_record}

    main([record_train], [record_valid], args)
