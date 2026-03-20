import os.path
import glob
import math
import argparse
import random
from collections import defaultdict
import numpy as np
import logging
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch

from utils import utils_logger
from utils import utils_image as util
from utils import utils_option as option
from utils.utils_dist import get_dist_info, init_dist

from data.select_dataset import define_Dataset
from models.select_model import define_Model


'''
# --------------------------------------------
# training code for MSRResNet
# --------------------------------------------
# Kai Zhang (cskaizhang@gmail.com)
# github: https://github.com/cszn/KAIR
# --------------------------------------------
# https://github.com/xinntao/BasicSR
# --------------------------------------------
'''


def _safe_batch_int(batch_value):
    if batch_value is None:
        return None
    if torch.is_tensor(batch_value):
        if batch_value.numel() == 0:
            return None
        return int(batch_value.view(-1)[0].item())
    if isinstance(batch_value, (list, tuple)):
        if len(batch_value) == 0:
            return None
        return int(batch_value[0])
    try:
        return int(batch_value)
    except (TypeError, ValueError):
        return None


def _find_last_checkpoint_with_optional_resume_dir(path_opt, net_type, pretrained_key):
    models_dir = path_opt['models']
    pretrained_path = path_opt.get(pretrained_key)

    init_iter, init_path = option.find_last_checkpoint(
        models_dir,
        net_type=net_type,
        pretrained_path=pretrained_path
    )

    resume_models_dir = path_opt.get('resume_models')
    if init_iter == 0 and resume_models_dir:
        resume_iter, resume_path = option.find_last_checkpoint(
            resume_models_dir,
            net_type=net_type,
            pretrained_path=pretrained_path
        )
        if resume_iter > 0:
            return resume_iter, resume_path, resume_models_dir

    return init_iter, init_path, models_dir


def _cleanup_old_iteration_checkpoints(models_dir, current_step, keep_ema=True, keep_optimizer=True):
    keep_prefix = '{}_'.format(current_step)
    patterns = ['*_G.pth']
    if keep_ema:
        patterns.append('*_E.pth')
    if keep_optimizer:
        patterns.append('*_optimizerG.pth')

    for pattern in patterns:
        for checkpoint_path in glob.glob(os.path.join(models_dir, pattern)):
            filename = os.path.basename(checkpoint_path)
            token = filename.split('_', 1)[0]

            # Only prune iteration-based checkpoints such as "2000_G.pth".
            if not token.isdigit():
                continue
            if filename.startswith(keep_prefix):
                continue

            try:
                os.remove(checkpoint_path)
            except OSError as err:
                print('Warning: failed to remove old checkpoint [{}]: {}'.format(checkpoint_path, err))


def main(json_path='options/train_msrresnet_psnr.json'):

    '''
    # ----------------------------------------
    # Step--1 (prepare opt)
    # ----------------------------------------
    '''

    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default=json_path, help='Path to option JSON file.')
    parser.add_argument('--launcher', default='pytorch', help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--dist', default=False)

    opt = option.parse(parser.parse_args().opt, is_train=True)
    opt['dist'] = parser.parse_args().dist

    alloc_conf = opt.get('train', {}).get('alloc_conf', opt.get('train', {}).get('cuda_alloc_conf'))
    if alloc_conf:
        os.environ['PYTORCH_ALLOC_CONF'] = str(alloc_conf)
        print('Using PYTORCH_ALLOC_CONF={}'.format(os.environ['PYTORCH_ALLOC_CONF']))

    # ----------------------------------------
    # distributed settings
    # ----------------------------------------
    if opt['dist']:
        init_dist('pytorch')
    opt['rank'], opt['world_size'] = get_dist_info()

    if opt['rank'] == 0:
        util.mkdirs((path for key, path in opt['path'].items() if 'pretrained' not in key and key != 'resume_models'))

    # ----------------------------------------
    # update opt
    # ----------------------------------------
    # -->-->-->-->-->-->-->-->-->-->-->-->-->-
    init_iter_G, init_path_G, ckpt_dir_G = _find_last_checkpoint_with_optional_resume_dir(
        opt['path'],
        net_type='G',
        pretrained_key='pretrained_netG'
    )
    init_iter_E, init_path_E, ckpt_dir_E = _find_last_checkpoint_with_optional_resume_dir(
        opt['path'],
        net_type='E',
        pretrained_key='pretrained_netE'
    )
    opt['path']['pretrained_netG'] = init_path_G
    opt['path']['pretrained_netE'] = init_path_E
    init_iter_optimizerG, init_path_optimizerG, ckpt_dir_optimizerG = _find_last_checkpoint_with_optional_resume_dir(
        opt['path'],
        net_type='optimizerG',
        pretrained_key='pretrained_optimizerG'
    )
    opt['path']['pretrained_optimizerG'] = init_path_optimizerG

    if init_iter_G > 0:
        print('Resuming G at iter {} from [{}].'.format(init_iter_G, ckpt_dir_G))
    if init_iter_E > 0:
        print('Resuming E at iter {} from [{}].'.format(init_iter_E, ckpt_dir_E))
    if init_iter_optimizerG > 0:
        print('Resuming optimizerG at iter {} from [{}].'.format(init_iter_optimizerG, ckpt_dir_optimizerG))

    current_step = max(init_iter_G, init_iter_E, init_iter_optimizerG)

    border = opt['scale']
    # --<--<--<--<--<--<--<--<--<--<--<--<--<-

    # ----------------------------------------
    # save opt to  a '../option.json' file
    # ----------------------------------------
    if opt['rank'] == 0:
        option.save(opt)

    # ----------------------------------------
    # return None for missing key
    # ----------------------------------------
    opt = option.dict_to_nonedict(opt)

    # ----------------------------------------
    # configure logger
    # ----------------------------------------
    if opt['rank'] == 0:
        logger_name = 'train'
        utils_logger.logger_info(logger_name, os.path.join(opt['path']['log'], logger_name+'.log'))
        logger = logging.getLogger(logger_name)
        logger.info(option.dict2str(opt))

    # ----------------------------------------
    # seed
    # ----------------------------------------
    seed = opt['train']['manual_seed']
    if seed is None:
        seed = random.randint(1, 10000)
    print('Random seed: {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    '''
    # ----------------------------------------
    # Step--2 (creat dataloader)
    # ----------------------------------------
    '''

    # ----------------------------------------
    # 1) create_dataset
    # 2) creat_dataloader for train and test
    # ----------------------------------------
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_set = define_Dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt['dataloader_batch_size']))
            if opt['rank'] == 0:
                logger.info('Number of train images: {:,d}, iters: {:,d}'.format(len(train_set), train_size))
            if opt['dist']:
                train_sampler = DistributedSampler(train_set, shuffle=dataset_opt['dataloader_shuffle'], drop_last=True, seed=seed)
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size']//opt['num_gpu'],
                                          shuffle=False,
                                          num_workers=dataset_opt['dataloader_num_workers']//opt['num_gpu'],
                                          drop_last=True,
                                          pin_memory=True,
                                          sampler=train_sampler)
            else:
                train_loader = DataLoader(train_set,
                                          batch_size=dataset_opt['dataloader_batch_size'],
                                          shuffle=dataset_opt['dataloader_shuffle'],
                                          num_workers=dataset_opt['dataloader_num_workers'],
                                          drop_last=True,
                                          pin_memory=True)

        elif phase == 'test':
            test_set = define_Dataset(dataset_opt)
            test_loader = DataLoader(test_set, batch_size=1,
                                     shuffle=False, num_workers=1,
                                     drop_last=False, pin_memory=True)
        else:
            raise NotImplementedError("Phase [%s] is not recognized." % phase)

    '''
    # ----------------------------------------
    # Step--3 (initialize model)
    # ----------------------------------------
    '''

    model = define_Model(opt)
    model.init_train()
    if opt['rank'] == 0:
        logger.info(model.info_network())
        logger.info(model.info_params())

    '''
    # ----------------------------------------
    # Step--4 (main training)
    # ----------------------------------------
    '''

    for epoch in range(1000000):  # keep running
        if opt['dist']:
            train_sampler.set_epoch(epoch + seed)

        for i, train_data in enumerate(train_loader):

            current_step += 1

            # -------------------------------
            # 1) update learning rate
            # -------------------------------
            model.update_learning_rate(current_step)

            # -------------------------------
            # 2) feed patch pairs
            # -------------------------------
            model.feed_data(train_data)

            # -------------------------------
            # 3) optimize parameters
            # -------------------------------
            model.optimize_parameters(current_step)

            # -------------------------------
            # 4) training information
            # -------------------------------
            if current_step % opt['train']['checkpoint_print'] == 0 and opt['rank'] == 0:
                logs = model.current_log()  # such as loss
                message = '<epoch:{:3d}, iter:{:8,d}, lr:{:.3e}> '.format(epoch, current_step, model.current_learning_rate())
                for k, v in logs.items():  # merge log information into message
                    message += '{:s}: {:.3e} '.format(k, v)
                logger.info(message)

            # -------------------------------
            # 5) save model
            # -------------------------------
            if current_step % opt['train']['checkpoint_save'] == 0 and opt['rank'] == 0:
                keep_only_latest = bool(opt['train'].get('checkpoint_keep_only_latest', False))
                if keep_only_latest:
                    logger.info('Saving the model (keep latest checkpoint only).')
                else:
                    logger.info('Saving the model.')
                model.save(current_step)

                if keep_only_latest:
                    _cleanup_old_iteration_checkpoints(
                        models_dir=opt['path']['models'],
                        current_step=current_step,
                        keep_ema=opt['train'].get('E_decay', 0) > 0,
                        keep_optimizer=bool(opt['train'].get('G_optimizer_reuse', True))
                    )

            # -------------------------------
            # 6) testing
            # -------------------------------
            if current_step % opt['train']['checkpoint_test'] == 0 and opt['rank'] == 0:

                avg_psnr = 0.0
                idx = 0
                psnr_by_gap = defaultdict(list)

                for test_data in test_loader:
                    idx += 1
                    image_name_ext = os.path.basename(test_data['L_path'][0])
                    img_name, ext = os.path.splitext(image_name_ext)

                    img_dir = os.path.join(opt['path']['images'], img_name)
                    util.mkdir(img_dir)

                    model.feed_data(test_data)
                    model.test()

                    visuals = model.current_visuals()
                    E_img = util.tensor2uint(visuals['E'])
                    H_img = util.tensor2uint(visuals['H'])

                    # -----------------------
                    # save estimated image E
                    # -----------------------
                    save_img_path = os.path.join(img_dir, '{:s}_{:d}.png'.format(img_name, current_step))
                    util.imsave(E_img, save_img_path)

                    # -----------------------
                    # calculate PSNR
                    # -----------------------
                    current_psnr = util.calculate_psnr(E_img, H_img, border=border)

                    gap = _safe_batch_int(test_data.get('gap', None))
                    top_idx = _safe_batch_int(test_data.get('top_index', None))
                    mid_idx = _safe_batch_int(test_data.get('mid_index', None))
                    bottom_idx = _safe_batch_int(test_data.get('bottom_index', None))

                    if gap is not None and top_idx is not None and mid_idx is not None and bottom_idx is not None:
                        logger.info(
                            '{:->4d}--> {:>10s} | gap:{:>2d} | ({:05d},{:05d},{:05d}) | {:<4.2f}dB'.format(
                                idx, image_name_ext, gap, top_idx, mid_idx, bottom_idx, current_psnr
                            )
                        )
                    elif gap is not None:
                        logger.info('{:->4d}--> {:>10s} | gap:{:>2d} | {:<4.2f}dB'.format(idx, image_name_ext, gap, current_psnr))
                    else:
                        logger.info('{:->4d}--> {:>10s} | {:<4.2f}dB'.format(idx, image_name_ext, current_psnr))

                    avg_psnr += current_psnr
                    if gap is not None:
                        psnr_by_gap[int(gap)].append(float(current_psnr))

                avg_psnr = avg_psnr / idx

                # testing log
                logger.info('<epoch:{:3d}, iter:{:8,d}, Average PSNR : {:<.2f}dB\n'.format(epoch, current_step, avg_psnr))

                if len(psnr_by_gap) > 0:
                    logger.info('Per-gap PSNR summary:')
                    for g in sorted(psnr_by_gap.keys()):
                        values = psnr_by_gap[g]
                        avg_gap_psnr = sum(values) / len(values)
                        status = 'OK' if avg_gap_psnr >= 26 else ('WARN' if avg_gap_psnr >= 24 else 'LOW')
                        logger.info('  gap={:2d} avg PSNR={:.2f}dB [{}]'.format(g, avg_gap_psnr, status))

if __name__ == '__main__':
    main()
