# -*- coding: utf-8 -*-
# @Time        : 16/1/2019 5:49 PM
# @Description :
# @Author      : li rui hui
# @Email       : ruihuili@gmail.com
import tensorflow as tf
from Common import ops
from tf_ops.sampling.tf_sampling import gather_point, farthest_point_sample
class Generator(object):
    def __init__(self, opts,is_training, name="Generator"):
        self.opts = opts
        self.is_training = is_training
        self.name = name
        self.reuse = False
        self.num_point = self.opts.patch_num_point
        self.up_ratio = self.opts.up_ratio
        self.up_ratio_real = self.up_ratio + self.opts.more_up
        self.out_num_point = int(self.num_point*self.up_ratio)

    def __call__(self, inputs):
        with tf.variable_scope(self.name, reuse=self.reuse):

            features = ops.feature_extraction(inputs, scope='feature_extraction', is_training=self.is_training, bn_decay=None)

            # H = ops.up_projection_unit(features, self.up_ratio_real, scope="up_projection_unit", is_training=self.is_training, bn_decay=None)
            H = ops.Feature_Up_Sampling_Coarse(features, self.up_ratio_real, scope="feature_upsampling_unit", is_training=self.is_training, bn_decay=None)

            coord = ops.conv2d(H, 64, [1, 1],
                               padding='VALID', stride=[1, 1],
                               bn=False, is_training=self.is_training,
                               scope='fc_layer1', bn_decay=None)

            coord = ops.conv2d(coord, 3, [1, 1],
                               padding='VALID', stride=[1, 1],
                               bn=False, is_training=self.is_training,
                               scope='fc_layer2', bn_decay=None,
                               activation_fn=None, weight_decay=0.0)
            outputs_coarse0 = tf.squeeze(coord, [2])

            offset0 = ops.Res_Coordinate_Refine(outputs_coarse0, H, scope='Coarse_layer_0',
                                               up_ratio=self.up_ratio_real, is_training=self.is_training)
            outputs_coarse1 = offset0 + outputs_coarse0
            offset1 = ops.Res_Coordinate_Refine(outputs_coarse1, H, scope='Coarse_layer_1',
                                               up_ratio=self.up_ratio_real, is_training=self.is_training)
            outputs_coarse2 = offset1 + outputs_coarse1
            offset2 = ops.Res_Coordinate_Refine(outputs_coarse2, H, scope='Coarse_layer_2',
                                                up_ratio=self.up_ratio_real, is_training=self.is_training)
            outputs_coarse3 = offset2 + outputs_coarse2

        self.reuse = True
        self.variables = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, self.name)  # 返回 tf.GraphKeys.TRAINABLE_VARIABLES 中 名字是 self.name 的可训练变量
        return outputs_coarse3, outputs_coarse2, outputs_coarse1, outputs_coarse0