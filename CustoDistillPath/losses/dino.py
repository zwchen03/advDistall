# cite from https://github.com/lucidrains/vit-pytorch
import copy
from functools import partial

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

# helper functions

def exists(val):
    return val is not None

def default(val, default):
    return val if exists(val) else default

def get_module_device(module):
    return next(module.parameters()).device

def set_requires_grad(model, val):
    for p in model.parameters():
        p.requires_grad = val

# loss function # (algorithm 1 in the paper)

def loss_fn(
    teacher_logits,
    student_logits,
    teacher_temp,
    student_temp,
    centers,
    eps = 1e-20
):
    teacher_logits = teacher_logits.detach()
    student_probs = (student_logits / student_temp).softmax(dim = -1)
    teacher_probs = ((teacher_logits - centers) / teacher_temp).softmax(dim = -1)
    return - (teacher_probs * torch.log(student_probs + eps)).sum(dim = -1).mean()



# exponential moving average

class EMA():
    def __init__(self, beta):
        super().__init__()
        self.beta = beta

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

def update_moving_average(ema_updater, ma_model, current_model):
    for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
        old_weight, up_weight = ma_params.data, current_params.data
        ma_params.data = ema_updater.update_average(old_weight, up_weight)

    # 同步 Buffers (running_mean, running_var):Buffer 不需要做 EMA 平滑，直接覆盖即可，因为 Student 的统计量就是当前最准的
    for current_buffer, ma_buffer in zip(current_model.buffers(), ma_model.buffers()):
        ma_buffer.data.copy_(current_buffer.data)




# main class
class Dino(nn.Module):
    def __init__(
        self,
        net,
        student_temp = 0.1,
        teacher_temp = 0.04,
        moving_average_decay = 0.996,
        center_moving_average_decay = 0.9,
    ):
        super().__init__()


        self.student_encoder = net.module if isinstance(net, DDP) else net
        self.teacher_encoder = copy.deepcopy(self.student_encoder)

        set_requires_grad(self.teacher_encoder, False)
        self.teacher_encoder.eval()  # 教师模型始终保持评估模式，确保 Dropout/BatchNorm 行为正确

        self.teacher_ema_updater = EMA(moving_average_decay)

        self.register_buffer('teacher_centers', torch.zeros(1,  self.student_encoder.ssl_out_dim)) # 这是一个缓冲区，用来存储老师网络输出的平均值。
        self.register_buffer('last_teacher_centers',  torch.zeros(1,  self.student_encoder.ssl_out_dim)) # 这是一个缓冲区，用来存储老师网络输出的平均值。

        self.teacher_centering_ema_updater = EMA(center_moving_average_decay) # 更新教师平均值的EMA更新器

        self.student_temp = student_temp
        self.teacher_temp = teacher_temp

        # 确保老师和学生在同一个设备
        device = get_module_device(net)
        self.to(device)

    def train(self, mode=True):
        super().train(mode)
        self.teacher_encoder.eval()
        return self

    def reset_moving_average(self): # 重置教师编码器的移动平均
        del self.teacher_encoder
        self.teacher_encoder = copy.deepcopy(self.student_encoder)
        set_requires_grad(self.teacher_encoder, False)
        self.teacher_encoder.eval()  # 教师模型始终保持评估模式

    def update_moving_average(self): # 更新教师网络的参数 和 中心化向量
        assert self.teacher_encoder is not None, 'target encoder has not been created yet' # 如果教师编码器为None，则报错
        update_moving_average(self.teacher_ema_updater, self.teacher_encoder, self.student_encoder) # 更新教师编码器的移动平均

        new_teacher_centers = self.teacher_centering_ema_updater.update_average(self.teacher_centers, self.last_teacher_centers)
        self.teacher_centers.copy_(new_teacher_centers) # 更新教师中心的移动平均

    def forward(
        self,
        student_proj_one,student_proj_two,
        global_image_one,global_image_two,
        student_temp = None,
        teacher_temp = None,
        update_centers = True  # 新增参数：控制是否更新centers（validation时设为False）
    ):

        with torch.no_grad():
            teacher_proj_one, teacher_proj_two = self.teacher_encoder.get_ssl_features(image_one=global_image_one, image_two=global_image_two)

        #  partial：把一个函数的某些参数“固定”住（预设好），从而生成一个新的函数。这个新函数在调用时，只需要传入剩下的参数即可
        loss_fn_ = partial(
            loss_fn,
            student_temp = default(student_temp, self.student_temp),
            teacher_temp = default(teacher_temp, self.teacher_temp),
            centers = self.teacher_centers
        )

        # 只在训练时更新centers
        if update_centers:
            teacher_logits_avg = torch.cat((teacher_proj_one, teacher_proj_two)).mean(dim = 0, keepdim=True)

            if dist.is_initialized():
                dist.all_reduce(teacher_logits_avg, op=dist.ReduceOp.SUM)
                teacher_logits_avg /= dist.get_world_size()

            self.last_teacher_centers.copy_(teacher_logits_avg)

        loss = (loss_fn_(teacher_proj_one, student_proj_two) + loss_fn_(teacher_proj_two, student_proj_one)) / 2
        return loss
