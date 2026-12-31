# -*- coding: utf-8 -*-
# @Time        : 16/1/2019 5:49 PM
# @Description :
# @Author      : li rui hui
# @Email       : ruihuili@gmail.com

import tensorflow as tf
from Common import ops

class Discriminator(object):
    def __init__(self, opts,is_training, name="Discriminator"):
        self.opts = opts
        self.is_training = is_training
        self.name = name
        self.reuse = False
        self.bn = False
        self.start_number = 32
        #print('start_number:',self.start_number)

    def __call__(self, inputs):
        with tf.variable_scope(self.name, reuse=self.reuse):
            inputs = tf.expand_dims(inputs,axis=2)
            with tf.variable_scope('encoder_0', reuse=tf.AUTO_REUSE):
                features = ops.mlp_conv(inputs, [self.start_number, self.start_number * 2])
                features_global = tf.reduce_max(features, axis=1, keep_dims=True, name='maxpool_0')
                features = tf.concat([features, tf.tile(features_global, [1, tf.shape(inputs)[1],1, 1])], axis=-1)
                features = ops.attention_unit(features, is_training=self.is_training)
            with tf.variable_scope('encoder_1', reuse=tf.AUTO_REUSE):
                features = ops.mlp_conv(features, [self.start_number * 4, self.start_number * 8])
                features = tf.reduce_max(features, axis=1, name='maxpool_1')

            with tf.variable_scope('decoder', reuse=tf.AUTO_REUSE):
                outputs = ops.mlp(features, [self.start_number * 8, 1])
                outputs = tf.reshape(outputs, [-1, 1])

        self.reuse = True
        self.variables = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, self.name)

        return outputs

class Sim_Discriminator(object):
    def __init__(self, opts,is_training, name="Discriminator"):
        self.opts = opts
        self.is_training = is_training
        self.name = name
        self.reuse = False
        self.bn = False

    def __call__(self, inputs):
        with tf.variable_scope(self.name, reuse=self.reuse):
            inputs = tf.expand_dims(inputs,axis=2)
            with tf.variable_scope('encoder_0', reuse=tf.AUTO_REUSE):
                features_0 = ops.mlp_conv(inputs, [16, 32]) # (16,32)
            with tf.variable_scope('encoder_1', reuse=tf.AUTO_REUSE):
                features_1 = ops.mlp_conv(features_0, [32, 64]) # (32, 64)
            with tf.variable_scope('encoder_2', reuse=tf.AUTO_REUSE):
                features_2 = ops.mlp_conv(features_1, [64, 128]) # (64, 128)
            with tf.variable_scope('encoder_3', reuse=tf.AUTO_REUSE):
                features_3 = ops.mlp_conv(features_2, [128, 256]) # (128, 256)
            feature_total = tf.concat([features_0, features_1, features_2, features_3], axis = 3)
            features_global = tf.reduce_max(features_3, axis=1, keep_dims=True, name='maxpool_0')
            features = tf.concat([feature_total, tf.tile(features_global, [1, tf.shape(inputs)[1], 1, 1])], axis=-1)
            #Self_attenion
            features = ops.attention_unit(features, is_training=self.is_training)
            features = tf.squeeze(features, axis = 2)
            with tf.variable_scope('decoder', reuse=tf.AUTO_REUSE):
                outputs = ops.mlp(features, [256, 1])  # (256, 64, 1)
                # outputs = tf.reshape(outputs, [-1, 1])

        self.reuse = True
        self.variables = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, self.name)

        return outputs


class Patch_Discriminator(object):
    def __init__(self, opts,is_training, name="Patch_Discriminator"):
        self.opts = opts
        self.is_training = is_training
        self.name = name
        self.reuse = False
        self.bn = False
        self.start_number = 32

    def __call__(self, inputs):
        with tf.variable_scope(self.name, reuse=self.reuse):
            divide_ratio = 2
            l0_points = None
            num_point = inputs.get_shape()[1].value

            with tf.variable_scope('encoder_0', reuse=tf.AUTO_REUSE):
                l1_xyz, features = ops.pointnet_sa_module_msg(inputs, l0_points,
                                   int(num_point / 8), [0.1, 0.2, 0.3], [16, 32, 96],
                                   [[32 // divide_ratio, 32 // divide_ratio, 64 // divide_ratio],
                                   [64 // divide_ratio, 64 // divide_ratio, 128 // divide_ratio],
                                   [96 // divide_ratio, 96 // divide_ratio, 256 // divide_ratio]],
                                   scope='SA_Layer', use_nchw=False)
            #     inputs = tf.expand_dims(inputs, axis=2)
            #     f_global = ops.mlp_conv(inputs, [self.start_number, self.start_number * 2])
            #     features_global = tf.reduce_max(f_global, axis=1, keep_dims=True, name='maxpool_0')
            #     features = tf.expand_dims(features, axis = 2)
            #     features = tf.concat([features, tf.tile(features_global, [1, int(num_point / 8), 1, 1])], axis=-1)
            #
            # # features = ops.attention_unit(features, is_training=self.is_training)
            # with tf.variable_scope('encoder_1', reuse=tf.AUTO_REUSE):
            #     features = ops.mlp_conv(features, [self.start_number * 4, self.start_number * 8])
            #     features = tf.reduce_max(features, axis=1, name='maxpool_1')

            with tf.variable_scope('decoder', reuse=tf.AUTO_REUSE):
                outputs = ops.mlp(features, [self.start_number * 3, 1])
                # outputs = tf.reshape(outputs, [-1, 1])

            #patch_values = ops.mlp_conv(l1_points, [1], bn=None, bn_params=None)

        self.reuse = True
        self.variables = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, self.name)

        return outputs


class Discriminator_DGCNN(object):
    def __init__(self, opts,is_training, name="Discriminator"):
        self.opts = opts
        self.is_training = is_training
        self.name = name
        self.reuse = False
        self.bn = False
        self.output_dims = 32  # 特征维度
        self.k = 20  # 最近邻的个数
        self.weight_decay = 0.0  # 默认没有 L2正则
        #print('start_number:',self.start_number)

    def __call__(self, inputs):
        with tf.variable_scope(self.name, reuse=self.reuse):
            with tf.variable_scope('encoder', reuse=tf.AUTO_REUSE):
                use_bn = False
                use_ibn = False
                # DGCNN
                inputs = tf.expand_dims(inputs, axis=2)  # [B, N, 1, C]

                feature1 = ops.conv2d(inputs, self.output_dims, [1, 1],
                                      padding='VALID', scope='edge_conv1', is_training=self.is_training, bn=use_bn,
                                      ibn=use_ibn, weight_decay=self.weight_decay)  # [B,N,1,C]
                feature1 = tf.squeeze(feature1, axis=2)  # [B, N ,C]
                feature2 = ops.Edge_conv(feature1, self.output_dims * 2, self.k, scope='edge_conv2', use_bn=use_bn,
                                         is_training=self.is_training, weight_decay=self.weight_decay)  # [B,N, C1 = 64]
                feature3 = ops.Edge_conv(feature2, self.output_dims * 2, self.k, scope='edge_conv3',use_bn=use_bn,
                                         is_training=self.is_training, weight_decay=self.weight_decay) # [B,N, C1 = 64]

                feature_total = tf.concat([feature1, feature2, feature3], axis=-1)
                feature_total = tf.expand_dims(feature_total, axis=2)  # [B, N, 1, C]
                feature_total = ops.conv2d(feature_total, 128, [1, 1],
                                      padding='VALID', scope='edge_conv4', is_training=self.is_training, bn=use_bn, ibn=use_ibn,
                                      weight_decay=self.weight_decay)  # [B,N,1,C]
                # Max_pooling
                feature_total = tf.reduce_max(feature_total, axis=1, name='maxpool_0')  # [B,1,C]

            with tf.variable_scope('decoder', reuse=tf.AUTO_REUSE):
                feature_total = ops.mlp(feature_total, [128, 1])   # [B, 1, 1]
                feature_total = tf.reshape(feature_total, [-1, 1])  # [B,1]

        self.reuse = True
        self.variables = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, self.name)

        return feature_total

class Double_Head_Discriminator(object):
    def __init__(self, opts, is_training, name="Discriminator"):
        self.opts = opts
        self.is_training = is_training
        self.name = name
        self.reuse = False
        self.bn = False
        self.start_number = 32  # 特征维度
        self.k = 6  # 最近邻的个数
        self.weight_decay = 0.0  # 默认没有 L2正则
        # print('start_number:',self.start_number)

    def __call__(self, inputs, edge_inputs):
        with tf.variable_scope(self.name, reuse=self.reuse):
            #input = inputs
            inputs = tf.expand_dims(inputs, axis=2)
            with tf.variable_scope('encoder_0_global', reuse=tf.AUTO_REUSE):
                features = ops.mlp_conv(inputs, [self.start_number, self.start_number * 2])
                features_global = tf.reduce_max(features, axis=1, keep_dims=True, name='maxpool_0_global')
                features = tf.concat([features, tf.tile(features_global, [1, tf.shape(inputs)[1], 1, 1])], axis=-1)
                #PT_1 = ops.Point_Transformer(input, features, self.start_number * 4, knn=32, scope='Transformer_Layer1',
                #                                is_training=self.is_training, use_bn=False, use_ibn=False)
                #features = tf.nn.relu(features + PT_1)
                features = ops.attention_unit(features, is_training=self.is_training)
            with tf.variable_scope('encoder_1_global', reuse=tf.AUTO_REUSE):
                features = ops.mlp_conv(features, [self.start_number * 4, self.start_number * 8])
                features = ops.SE_NET(features, scope='SE-Attention_0', is_training=self.is_training)
                # Max_pooling
                features = tf.reduce_max(features, axis=1, name='maxpool_1_global')

            # DGCNN
            edge_inputs = tf.expand_dims(edge_inputs, axis=2)  # [B, N, 1, C]
            with tf.variable_scope('encoder_0_edge', reuse=tf.AUTO_REUSE):
                features1 = ops.mlp_conv(edge_inputs, [self.start_number, self.start_number * 2])
                features1_global = tf.reduce_max(features1, axis=1, keep_dims=True, name='maxpool_0_edge')
                features1 = tf.concat([features1, tf.tile(features1_global, [1, tf.shape(edge_inputs)[1], 1, 1])],
                                      axis=-1)
                # PT_0 = ops.Point_Transformer(edge_input, features1, self.start_number * 4, knn=8, scope='Transformer_Layer2',
                #                              is_training=self.is_training, use_bn=False, use_ibn=False)
                # features1 = tf.nn.relu(features1 + PT_0)
                features1 = ops.attention_unit(features1, is_training=self.is_training)
            with tf.variable_scope('encoder_1_edge', reuse=tf.AUTO_REUSE):
                features1 = ops.mlp_conv(features1, [self.start_number * 4, self.start_number * 8])
                features1 = ops.SE_NET(features1, scope='SE-Attention_1', is_training=self.is_training)
                # Max_pooling
                features1 = tf.reduce_max(features1, axis=1, name='maxpool_1_edge')

            output = tf.concat([features1, features], axis=-1)  # [B,1,2C]

            with tf.variable_scope('decoder', reuse=tf.AUTO_REUSE):
                output2 = ops.mlp(output, [self.start_number * 8, self.start_number * 4, 1])  # [B, 1, 1]
                output2 = tf.reshape(output2, [-1, 1])  # [B,1]


        self.reuse = True
        self.variables = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, self.name)

        return output2


