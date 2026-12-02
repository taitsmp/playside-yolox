#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import torch


class DataPrefetcher:
    """
    DataPrefetcher is inspired by code of following file:
    https://github.com/NVIDIA/apex/blob/master/examples/imagenet/main_amp.py
    It could speedup your pytorch dataloader. For more information, please check
    https://github.com/NVIDIA/apex/issues/304#issuecomment-493562789.
    """

    def __init__(self, loader, device=None):
        self.loader = iter(loader)
        if device is None:
            self.use_cuda = torch.cuda.is_available()
            self.device = torch.device("cuda" if self.use_cuda else "cpu")
        else:
            self.device = torch.device(device)
            self.use_cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(device=self.device) if self.use_cuda else None
        self.input_cuda = self._input_cuda_for_image
        self.record_stream = self._record_stream_for_image
        self.preload()

    def preload(self):
        try:
            self.next_input, self.next_target, _, _ = next(self.loader)
        except StopIteration:
            self.next_input = None
            self.next_target = None
            return

        if self.use_cuda:
            with torch.cuda.stream(self.stream):
                self.input_cuda()
                self.next_target = self.next_target.to(self.device, non_blocking=True)
        elif self.device.type != "cpu":
            self.next_input = self.next_input.to(self.device)
            self.next_target = self.next_target.to(self.device)

    def next(self):
        if self.use_cuda:
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_stream(self.stream)
        input = self.next_input
        target = self.next_target
        if self.use_cuda:
            if input is not None:
                self.record_stream(input)
            if target is not None:
                target.record_stream(cur_stream)
        self.preload()
        return input, target

    def _input_cuda_for_image(self):
        self.next_input = self.next_input.to(self.device, non_blocking=True)

    def _record_stream_for_image(self, input):
        input.record_stream(torch.cuda.current_stream(self.device))
