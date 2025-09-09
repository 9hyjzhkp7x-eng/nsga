import torch.nn as nn
import torch

class Loss(nn.Module):
    def __init__(self):
        super(Loss, self).__init__()
        self.log_sigma_dis = nn.Parameter(torch.tensor(0.0))  # 可学习的对数标准差
        self.log_sigma_in = nn.Parameter(torch.tensor(0.0))  # 可学习的对数标准差
        self.huber = nn.SmoothL1Loss(beta=10)

    def forward(self, dis_output, in_output, dis_target, in_target):
        loss_dis = self.huber(dis_output, dis_target)
        loss_in = self.huber(in_output, in_target)

        # 不确定性加权的总损失
        sigma_dis = torch.exp(self.log_sigma_dis)
        sigma_in = torch.exp(self.log_sigma_in)
        total_loss = (1 / (2 * sigma_dis ** 2)) * loss_dis + self.log_sigma_dis + \
                     (1 / (2 * sigma_in ** 2)) * loss_in + self.log_sigma_in

        return total_loss, loss_dis, loss_in