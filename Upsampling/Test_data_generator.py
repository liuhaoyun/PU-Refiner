from tf_ops.sampling.tf_sampling import farthest_point_sample , gather_point
import tensorflow as tf
from glob import glob
import numpy as np
import os
from Common import model_utils
from Common import pc_util

test_data = '/home/vim/SR_GAN/SRGAN_0/test_data/8192/*.xyz'
samples = glob(test_data) # 通过 glob 遍历所有测试数据的路径，以 list 形式存储
len = 0

if __name__=='__main__':


    with tf.Session() as sess:
        for i in samples:
            point = pc_util.load(samples[len])  # 测试样本点云
            point = tf.convert_to_tensor(point)
            point = tf.expand_dims(point,axis = 0)

            idx = farthest_point_sample(8192,  point)
            sampleData = gather_point(point, idx)
            sampleData =tf.squeeze(sampleData,axis = 0)
            output_data = sess.run(sampleData)

            filepath, tempfilename = os.path.split(i)
            filename, extension = os.path.splitext(tempfilename)
            filename = filename + '_8192'
            output_path = os.path.join(filepath, filename)
            # output downsampling point cloud
            np.savetxt(output_path + '.xyz', output_data, fmt='%.6f')
            len += 1

