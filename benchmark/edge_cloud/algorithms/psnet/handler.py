import torch
import numpy as np


class Handler:

    def __init__(self, cfg):
        self.batch = cfg.batch
        self.task_n = cfg.task_n
        self.delay = cfg.delay
        self.cpu_idx = 0
        self.io_idx = 1
        self.bandwidth_idx = 2
        self.ram_idx = 3
        self.timestamp_idx = 4
        self.duration_idx = 5
        self.time_remain_idx = 4
        self.resource_n = 4

    def objective_handler(self, edge_task_list, cloud_task_list):
        """
        inputs: (batch, task_n, 8), input tasks
        tours: (batch, task_n), predicted tours
        """
        running_time_batch, waiting_time_batch = [], []
        for edge_tasks, cloud_tasks in zip(edge_task_list, cloud_task_list):
            running_time, waiting_time = self.get_reward(np.array(edge_tasks), np.array(cloud_tasks))
            running_time_batch.append(running_time)
            waiting_time_batch.append(waiting_time)
        return torch.tensor(running_time_batch, dtype=torch.float32), torch.tensor(waiting_time_batch,
                                                                                   dtype=torch.float32)

    def get_reward(self, edge_task_list, cloud_task_list):
        """
        :param
        edge_task_list: 在边端执行的任务序列
        cloud_task_list: 在云端执行的任务序列
        :returns
        running_time, waiting_time
        """
        running_time_edge = 0
        sum_waiting_time_edge = 0
        server_resource_remain = np.array([1, 1, 1, 1], dtype=float)  # [CPU, IO, BANDWIDTH, RAM]
        # record tasks being executed within the server
        server_status_map = np.empty((0, 5))  # [CPU, IO, BANDWIDTH, RAM, TIME_REMAIN]

        for task in edge_task_list:
            task_resource_require = np.array(task[:self.resource_n])  # [CPU, IO, BANDWIDTH, RAM]
            # insufficient resources, running until resources are sufficient
            while np.any(np.greater(task_resource_require, server_resource_remain + 1e-9)):
                min_time_remain = np.min(server_status_map[:, self.time_remain_idx])
                delete_rows = server_status_map[server_status_map[:, self.time_remain_idx] == min_time_remain]
                # revert server resources
                server_resource_remain += np.sum(delete_rows[:, :self.resource_n], axis=0)
                # remove tasks
                server_status_map = np.delete(server_status_map,
                                              np.where(server_status_map[:, self.time_remain_idx] == min_time_remain),
                                              axis=0)
                # update running time
                running_time_edge += min_time_remain
                # update remaining time
                if server_status_map.size > 0:
                    server_status_map[:, self.time_remain_idx] -= min_time_remain
            # sufficient resources, directly placing task on the server
            task_in_server = np.concatenate((task[:self.resource_n], [task[self.duration_idx]]))
            server_status_map = np.vstack((server_status_map, task_in_server))
            # update waiting time
            sum_waiting_time_edge += running_time_edge + task[self.duration_idx] + task[self.timestamp_idx]
            # occupation of server resources
            server_resource_remain -= task_resource_require

        # complete remaining tasks
        if server_status_map.size > 0:
            max_time_remain = np.max(server_status_map[:, self.time_remain_idx])
            # update running time
            running_time_edge += max_time_remain

        # Bug fix: an empty cloud has no work and incurs no completion delay.
        cloud_task_list = np.asarray(cloud_task_list, dtype=float).reshape(-1, 6)
        running_time_cloud = (np.max(cloud_task_list[:, self.duration_idx]) + self.delay) if len(cloud_task_list) else 0.0
        sum_waiting_time_cloud = np.sum(cloud_task_list[:, self.timestamp_idx]) + np.sum(
            cloud_task_list[:, self.duration_idx])
        # average waiting time
        waiting_time = (sum_waiting_time_edge + sum_waiting_time_cloud) / (len(edge_task_list) + len(cloud_task_list))

        return max(running_time_edge, running_time_cloud), waiting_time

    def score_handler(self, pred_seq_1, pred_seq_2):
        """
        :param
        pred_seq_1: sequence predicted by actor net 1
        pred_seq_2: sequence predicted by actor net 2
        :returns
        final_seq: final sequence after score
        """
        final_seq = []
        for seq_1, seq_2 in zip(pred_seq_1, pred_seq_2):
            score = [0] * len(seq_1)
            for i in range(len(seq_1)):
                score[seq_1[i]] += i
                score[seq_2[i]] += i
            final_seq.append(np.argsort(score).tolist())
        return final_seq

    def decision_handler(self, task_list, final_seqs, edge_idx_list, cloud_idx_list):
        """
        判断任务是交给云还是在边缘
        idx 在edge_idx_list的排序中更靠前 - 边缘
        idx 在cloud_idx_list的排序中更靠前 - 云
        """
        edge_task_list, cloud_task_list = [], []
        for i, final_seq in enumerate(final_seqs):
            edge_tasks, cloud_tasks = [], []
            for idx in final_seq:
                task = task_list[i][idx]
                if edge_idx_list[i].index(idx) <= cloud_idx_list[i].index(idx):
                    # 边
                    edge_tasks.append(task)
                else:
                    # 云
                    cloud_tasks.append(task)
            edge_task_list.append(edge_tasks)
            cloud_task_list.append(cloud_tasks)
        return edge_task_list, cloud_task_list
