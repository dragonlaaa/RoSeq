import numpy as np
import pandas as pd
import torch
import random
from PIL import Image

from sklearn.preprocessing import LabelEncoder,StandardScaler
import pywt
from scipy import stats
def wave_tran_4(x):
    wave_1, wave_4 = pywt.dwt(x, 'db16')
    wave_1, wave_3 = pywt.dwt(wave_1, 'db16')
    wave_1, wave_2 = pywt.dwt(wave_1, 'db16')
    return wave_1, wave_2, wave_3, wave_4


def acc(choice, true_labels, wrong_labels):
    choice = np.array(choice)
    true = np.array(true_labels)
    wrong = np.array(wrong_labels)

    select = choice.nonzero()[0]
    precision = len((true[select] == wrong[select]).nonzero()[0]) / len(wrong[select])
    recall = len((true[select] == wrong[select]).nonzero()[0]) / len((true == wrong).nonzero()[0])
    #f1 = 2*precision*recall / (precision + recall)
    if precision + recall == 0:
        f1 = 0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision*100, recall*100, f1*100
class Data_Process():
    #print(data)
    def __init__(self, data, train=True, transform=None, target_transform=None, 
                 noise_type=None,  selected_index=None, confident=None, mode='test',df_train_noise_label=None,choice_list=None ):
        self.transform = transform
        self.target_transform = target_transform
        self.train = train  # training set or test set
        self.confident = confident
        self.noise_type=noise_type
        self.mode = mode
        self.selected_index=selected_index
        scaler = StandardScaler()
        if self.train:
            #feature=data.drop(['Label'], axis=1)
            feature = data.iloc[:, 7:83]
            if feature.isnull().any().any():
                #print("存在缺失值，使用中位数填充...")
                feature = feature.fillna(feature.median())  # [6](@ref)
            self.train_data = torch.tensor(feature.values)
            self.train_data  = scaler.fit_transform(self.train_data )
            self.train_labels = torch.tensor(data[['Label']].values)
            self.train_noisy_labels = torch.tensor(df_train_noise_label.reshape(df_train_noise_label.shape[0], 1))
            self.noise_or_not = torch.tensor([self.train_noisy_labels[i]==self.train_labels[i] 
                                 for i in range(self.train_noisy_labels.shape[0])])
            coutt = 0
            for i in range(self.train_noisy_labels.shape[0]):
                if self.noise_or_not[i]==0:
                    coutt=coutt+1

            print(coutt/self.train_noisy_labels.shape[0]*1.0)

            if choice_list is not None:
                self.choice_list = choice_list
                if self.mode == "label":
                    # print(self.choice_list, type(self.choice_list))
                    pred_idx = self.choice_list.nonzero()[0]
                elif self.mode == "unlabel":
                    pred_idx = (1 - self.choice_list).nonzero()[0]
                self.train_data = self.train_data[pred_idx]
                self.noise_label = [self.train_noisy_labels[i] for i in pred_idx]
                self.true_labels = [self.train_labels[i]  for i in pred_idx]
                self.noise_or_not_label =[self.noise_or_not[i]  for i in pred_idx]
                # print("%s data has a size of %d"%(self.mode,len(self.noise_label)))
                if self.mode == 'label':
                    precision, recall, f1 = acc(self.choice_list, self.train_noisy_labels,self.train_labels)
                    print("%s data has a size of %d" % (self.mode, len(pred_idx)))
                    print('Selection precision: %.3f | recall: %.3f | f1_score: %.3f' % (precision, recall, f1))
                    # log.write("%s data has a size of %d\n" % (self.mode, len(pred_idx)))
                    # log.write('Selection precision: %.3f | recall: %.3f | f1_score: %.3f\n' % (precision, recall, f1))
        else:
            feature = data.iloc[:, 7:83]
            if feature.isnull().any().any():
                feature = feature.fillna(feature.median())
            self.test_data = torch.tensor(feature.values)
            self.test_data  = scaler.fit_transform(self.test_data )
            self.test_labels = torch.tensor(data[['Label']].values)


    def select_by_index(self, train_data, train_noisy_labels,confident,selected_index):
        selected_img = []
        selected_target = []
        selected_confident=[]
        selected_idx=[]
        for index in selected_index:
           # print(index)
            img = train_data[index]
            target = train_noisy_labels[index]
            con=confident[index]
            selected_img.append(img)
            selected_target.append(target)
            selected_confident.append(con)
            selected_idx.append(index)
            #exit()
        return selected_img,selected_target,selected_confident,selected_idx

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        if self.train:
            if self.mode == 'label':
                img, target = self.train_data[index], self.noise_label[index]

                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
               # conf = self.confident[index]
               # idx=self.selected_index[index]
              #  return img, target, index, conf,  idx
                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'unlabel':
                img, target = self.train_data[index], self.noise_label[index]

                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)

               # return img, target, index, conf,  idx
                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'warmup':
                img, target = self.train_data[index], self.train_noisy_labels[index]
                #img = Image.fromarray(img.numpy(), mode='L')
                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index,self.noise_or_not[index],self.train_labels[index]
            if self.mode == 'eval_train':
                img, target = self.train_data[index], self.train_noisy_labels[index]

                    # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                        # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index,self.noise_or_not[index],self.train_labels[index]
        else:
            img, target = self.test_data[index], self.test_labels[index]

            if self.transform is not None:
                img = Image.fromarray(img.numpy(), mode='L')
                img = self.transform(img)
                # print(img.shape)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target, index
        # doing this so that it is consistent with all other datasets
        # to return a PIL Image



    
    def __len__(self):
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)


class Data_Process_scaler():
    # print(data)
    def __init__(self, data, train=True, transform=None, target_transform=None,
                 noise_type=None, INCV_b=0.2, INCV_c=0, random_state=0, selected_index=None, confident=None,
                 mode='test', df_train_noise_label=None, choice_list=None):
        self.transform = transform
        self.target_transform = target_transform
        self.train = train  # training set or test set
        scaler = StandardScaler()
        self.confident = confident
        self.noise_type = noise_type
        self.mode = mode
        self.selected_index = selected_index
        scaler = StandardScaler()
        if self.train:
            feature = data.drop(['Label'], axis=1)

            if feature.isnull().any().any():
                # print("存在缺失值，使用中位数填充...")
                feature = feature.fillna(feature.median())  # [6](@ref)

            self.train_data = torch.tensor(feature.values)
            self.train_data = scaler.fit_transform(self.train_data)
            #self.train_data = scaler.fit_transform(self.train_data)
            self.train_labels = torch.tensor(data[['Label']].values)
            # self.train_data = torch.tensor(data.drop(['Label'], axis=1).values)
            # self.train_labels = torch.tensor(data[['Label']].values)

            df_train_YY_noise = data[['Label']].copy()
            df_train_YY_noise.rename(columns={'Label': 'Label-noise'}, inplace=True)
            ##依据INCV_b和INCV_c重置数据标签
            YY_counts = data[['Label']].value_counts(sort=False).tolist()
            YY_change = np.zeros(len(YY_counts))

            for i in range(len(YY_counts)):

                if i == 0:
                    YY_change[i] = int(YY_counts[i] * INCV_b)
                else:
                    YY_change[i] = int(YY_counts[i] * INCV_c)
            ####
            rslt = []
            index = []
            random.seed(42)
            for i in range(len(YY_counts)):
                rslt.append(df_train_YY_noise[df_train_YY_noise['Label-noise'] == i].index.tolist())
                #   print(df_train_YY_noise[df_train_YY_noise['Label-noise'] == i].index.tolist())
                # print(rslt[i])
                # print(int(YY_change[i]))
                index.append(random.sample(rslt[i], int(YY_change[i])))

            for i in range(len(YY_counts)):

                if i == 0:
                    for idx in index[i]:
                        df_train_YY_noise.loc[idx, "Label-noise"] = random.randint(1,
                                                                                   (len(YY_counts) - 1))  # （这里要换成一个随机数）
                else:
                    for idx in index[i]:
                        df_train_YY_noise.loc[idx, "Label-noise"] = 0

            """
            print("======================================")
            print(type(df_train_YY_noise.values))
            print(df_train_YY_noise.values.shape)
            print(type(df_train_noise_label))
            print(df_train_noise_label[:100])
            print(df_train_noise_label.reshape(64424,1).shape)
            print(df_train_noise_label[:100])
            """
            # exit()
            self.train_noisy_labels = torch.tensor(df_train_YY_noise.values)
            # self.train_noisy_labels = torch.tensor(df_train_noise_label.reshape(df_train_noise_label.shape[0],1))
            # self.actual_noise_rate =
            # if(noise_type=="idn" or noise_type=="EQ-IDN"):
            if 1:
                self.train_noisy_labels = torch.tensor(df_train_noise_label.reshape(df_train_noise_label.shape[0], 1))
            self.noise_or_not = torch.tensor([self.train_noisy_labels[i] == self.train_labels[i]
                                              for i in range(self.train_noisy_labels.shape[0])])
            coutt = 0
            for i in range(self.train_noisy_labels.shape[0]):
                if self.noise_or_not[i] == 0:
                    coutt = coutt + 1

            print(coutt / self.train_noisy_labels.shape[0] * 1.0)
            # print(self.train_labels[:100])
            # exit()
            if choice_list is not None:
                self.choice_list = choice_list

                if self.mode == "label":
                    # print(self.choice_list, type(self.choice_list))
                    pred_idx = self.choice_list.nonzero()[0]
                elif self.mode == "unlabel":
                    pred_idx = (1 - self.choice_list).nonzero()[0]
                self.train_data = self.train_data[pred_idx]
                self.noise_label = [self.train_noisy_labels[i] for i in pred_idx]
                self.true_labels = [self.train_labels[i] for i in pred_idx]
                self.noise_or_not_label = [self.noise_or_not[i] for i in pred_idx]
                # print("%s data has a size of %d"%(self.mode,len(self.noise_label)))
                if self.mode == 'label':
                    precision, recall, f1 = acc(self.choice_list, self.train_noisy_labels, self.train_labels)
                    print("%s data has a size of %d" % (self.mode, len(pred_idx)))
                    print('Selection precision: %.3f | recall: %.3f | f1_score: %.3f' % (precision, recall, f1))
                    # log.write("%s data has a size of %d\n" % (self.mode, len(pred_idx)))
                    # log.write('Selection precision: %.3f | recall: %.3f | f1_score: %.3f\n' % (precision, recall, f1))

        else:
            feature = data.drop(['Label'], axis=1)

            if feature.isnull().any().any():
                # print("存在缺失值，使用中位数填充...")
                feature = feature.fillna(feature.median())

            # self.test_data = torch.tensor(data.drop(['Label'], axis=1).values)
            # self.test_labels = torch.tensor(data[['Label']].values)
            self.test_data = torch.tensor(feature.values)
            self.test_data = scaler.fit_transform(self.test_data)
            self.test_labels = torch.tensor(data[['Label']].values)

    def select_by_index(self, train_data, train_noisy_labels, confident, selected_index):
        selected_img = []
        selected_target = []
        selected_confident = []
        selected_idx = []
        for index in selected_index:
            # print(index)
            img = train_data[index]
            target = train_noisy_labels[index]
            con = confident[index]
            selected_img.append(img)
            selected_target.append(target)
            selected_confident.append(con)
            selected_idx.append(index)
            # exit()
        return selected_img, selected_target, selected_confident, selected_idx

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        if self.train:
            if self.mode == 'label':
                img, target = self.train_data[index], self.noise_label[index]
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'unlabel':
                img, target = self.train_data[index], self.noise_label[index]
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)

                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'warmup':
                img, target = self.train_data[index], self.train_noisy_labels[index]
                # img = Image.fromarray(img.numpy(), mode='L')
                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not[index], self.train_labels[index]
            if self.mode == 'eval_train':
                img, target = self.train_data[index], self.train_noisy_labels[index]

                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not[index], self.train_labels[index]
        else:
            img, target = self.test_data[index], self.test_labels[index]

            if self.transform is not None:
                img = Image.fromarray(img.numpy(), mode='L')
                img = self.transform(img)
                # print(img.shape)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target, index
        # doing this so that it is consistent with all other datasets
        # to return a PIL Image

    def __len__(self):
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)


class Data_Process_MTA():
    # print(data)
    def __init__(self, data, train=True, transform=None, target_transform=None,
                 noise_type=None, INCV_b=0.2, INCV_c=0, random_state=0, selected_index=None, confident=None,
                 mode='test', df_train_noise_label=None, choice_list=None):
        self.transform = transform
        self.target_transform = target_transform
        self.train = train  # training set or test set
        scaler = StandardScaler()
        self.confident = confident
        self.noise_type = noise_type
        self.mode = mode
        self.selected_index = selected_index
        #scaler = StandardScaler()
        if self.train:
            #feature = data.drop(['Label'], axis=1)
            feature = data.iloc[:, -480:]
            if feature.isnull().any().any():
                # print("存在缺失值，使用中位数填充...")
                feature = feature.fillna(feature.median())  # [6](@ref)
            matrix_0_cols = [f'matrix_0_{i}' for i in range(240)]
            matrix_1_cols = [f'matrix_1_{i}' for i in range(240)]

            matrix_0 = feature[matrix_0_cols].values
            matrix_1 = feature[matrix_1_cols].values
            features_ = np.stack([matrix_0, matrix_1], axis=1)
            self.train_data = torch.tensor(features_)
            self.train_labels = torch.tensor(data[['Label']].values)
            self.train_noisy_labels = torch.tensor(df_train_noise_label.reshape(df_train_noise_label.shape[0], 1))
            self.noise_or_not = torch.tensor([self.train_noisy_labels[i] == self.train_labels[i]
                                              for i in range(self.train_noisy_labels.shape[0])])
            coutt = 0
            for i in range(self.train_noisy_labels.shape[0]):
                if self.noise_or_not[i] == 0:
                    coutt = coutt + 1

            print(coutt / self.train_noisy_labels.shape[0] * 1.0)
            if choice_list is not None:
                self.choice_list = choice_list

                if self.mode == "label":
                    # print(self.choice_list, type(self.choice_list))
                    pred_idx = self.choice_list.nonzero()[0]
                elif self.mode == "unlabel":
                    pred_idx = (1 - self.choice_list).nonzero()[0]
                self.train_data = self.train_data[pred_idx]
                self.noise_label = [self.train_noisy_labels[i] for i in pred_idx]
                self.true_labels = [self.train_labels[i] for i in pred_idx]
                self.noise_or_not_label = [self.noise_or_not[i] for i in pred_idx]
                # print("%s data has a size of %d"%(self.mode,len(self.noise_label)))
                if self.mode == 'label':
                    precision, recall, f1 = acc(self.choice_list, self.train_noisy_labels, self.train_labels)
                    print("%s data has a size of %d" % (self.mode, len(pred_idx)))
                    print('Selection precision: %.3f | recall: %.3f | f1_score: %.3f' % (precision, recall, f1))
        else:
            #feature = data.drop(['Label'], axis=1)
            feature = data.iloc[:, -480:]

            if feature.isnull().any().any():
                # print("存在缺失值，使用中位数填充...")
                feature = feature.fillna(feature.median())
            matrix_0_cols = [f'matrix_0_{i}' for i in range(240)]
            matrix_1_cols = [f'matrix_1_{i}' for i in range(240)]

            matrix_0 = feature[matrix_0_cols].values
            matrix_1 = feature[matrix_1_cols].values
            features_ = np.stack([matrix_0, matrix_1], axis=1)

            self.test_data = torch.tensor(features_)
            #self.test_data = scaler.fit_transform(self.test_data)
            self.test_labels = torch.tensor(data[['Label']].values)

    def select_by_index(self, train_data, train_noisy_labels, confident, selected_index):
        selected_img = []
        selected_target = []
        selected_confident = []
        selected_idx = []
        for index in selected_index:
            img = train_data[index]
            target = train_noisy_labels[index]
            con = confident[index]
            selected_img.append(img)
            selected_target.append(target)
            selected_confident.append(con)
            selected_idx.append(index)
        return selected_img, selected_target, selected_confident, selected_idx

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        if self.train:
            if self.mode == 'label':
                img, target = self.train_data[index], self.noise_label[index]
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'unlabel':
                img, target = self.train_data[index], self.noise_label[index]
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)

                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'warmup':
                img, target = self.train_data[index], self.train_noisy_labels[index]
                # img = Image.fromarray(img.numpy(), mode='L')
                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not[index], self.train_labels[index]
            if self.mode == 'eval_train':
                img, target = self.train_data[index], self.train_noisy_labels[index]

                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not[index], self.train_labels[index]
        else:
            img, target = self.test_data[index], self.test_labels[index]
            if self.transform is not None:
                img = Image.fromarray(img.numpy(), mode='L')
                img = self.transform(img)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target, index

    def __len__(self):
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)

class Data_Process_iot():
    # print(data)
    def __init__(self, data, train=True, transform=None, target_transform=None,
                 noise_type=None, INCV_b=0.2, INCV_c=0, random_state=0, selected_index=None, confident=None,
                 mode='test', df_train_noise_label=None, choice_list=None):
        self.transform = transform
        self.target_transform = target_transform
        self.train = train  # training set or test set

        self.confident = confident
        self.noise_type = noise_type
        self.mode = mode
        self.selected_index = selected_index
        scaler = StandardScaler()
        if self.train:
            feature = data.drop(['Label'], axis=1)

            if feature.isnull().any().any():
                # print("存在缺失值，使用中位数填充...")
                feature = feature.fillna(feature.median())  # [6](@ref)

            self.train_data = torch.tensor(feature.values)
            self.train_data = scaler.fit_transform(self.train_data)
            #self.train_data = scaler.fit_transform(self.train_data)
            self.train_labels = torch.tensor(data[['Label']].values)
            # self.train_data = torch.tensor(data.drop(['Label'], axis=1).values)
            # self.train_labels = torch.tensor(data[['Label']].values)

            df_train_YY_noise = data[['Label']].copy()
            df_train_YY_noise.rename(columns={'Label': 'Label-noise'}, inplace=True)
            ##依据INCV_b和INCV_c重置数据标签
            YY_counts = data[['Label']].value_counts(sort=False).tolist()
            YY_change = np.zeros(len(YY_counts))

            for i in range(len(YY_counts)):

                if i == 0:
                    YY_change[i] = int(YY_counts[i] * INCV_b)
                else:
                    YY_change[i] = int(YY_counts[i] * INCV_c)
            ####
            rslt = []
            index = []
            random.seed(42)
            for i in range(len(YY_counts)):
                rslt.append(df_train_YY_noise[df_train_YY_noise['Label-noise'] == i].index.tolist())
                #   print(df_train_YY_noise[df_train_YY_noise['Label-noise'] == i].index.tolist())
                # print(rslt[i])
                # print(int(YY_change[i]))
                index.append(random.sample(rslt[i], int(YY_change[i])))

            for i in range(len(YY_counts)):

                if i == 0:
                    for idx in index[i]:
                        df_train_YY_noise.loc[idx, "Label-noise"] = random.randint(1,
                                                                                   (len(YY_counts) - 1))  # （这里要换成一个随机数）
                else:
                    for idx in index[i]:
                        df_train_YY_noise.loc[idx, "Label-noise"] = 0

            """
            print("======================================")
            print(type(df_train_YY_noise.values))
            print(df_train_YY_noise.values.shape)
            print(type(df_train_noise_label))
            print(df_train_noise_label[:100])
            print(df_train_noise_label.reshape(64424,1).shape)
            print(df_train_noise_label[:100])
            """
            # exit()
            self.train_noisy_labels = torch.tensor(df_train_YY_noise.values)
            # self.train_noisy_labels = torch.tensor(df_train_noise_label.reshape(df_train_noise_label.shape[0],1))
            # self.actual_noise_rate =
            # if(noise_type=="idn" or noise_type=="EQ-IDN"):
            if 1:
                self.train_noisy_labels = torch.tensor(df_train_noise_label.reshape(df_train_noise_label.shape[0], 1))
            self.noise_or_not = torch.tensor([self.train_noisy_labels[i] == self.train_labels[i]
                                              for i in range(self.train_noisy_labels.shape[0])])
            coutt = 0
            for i in range(self.train_noisy_labels.shape[0]):
                if self.noise_or_not[i] == 0:
                    coutt = coutt + 1

            print(coutt / self.train_noisy_labels.shape[0] * 1.0)
            # print(self.train_labels[:100])
            # exit()
            if choice_list is not None:
                self.choice_list = choice_list

                if self.mode == "label":
                    # print(self.choice_list, type(self.choice_list))
                    pred_idx = self.choice_list.nonzero()[0]
                elif self.mode == "unlabel":
                    pred_idx = (1 - self.choice_list).nonzero()[0]
                self.train_data = self.train_data[pred_idx]
                self.noise_label = [self.train_noisy_labels[i] for i in pred_idx]
                self.true_labels = [self.train_labels[i] for i in pred_idx]
                self.noise_or_not_label = [self.noise_or_not[i] for i in pred_idx]
                # print("%s data has a size of %d"%(self.mode,len(self.noise_label)))
                if self.mode == 'label':
                    precision, recall, f1 = acc(self.choice_list, self.train_noisy_labels, self.train_labels)
                    print("%s data has a size of %d" % (self.mode, len(pred_idx)))
                    print('Selection precision: %.3f | recall: %.3f | f1_score: %.3f' % (precision, recall, f1))
                    # log.write("%s data has a size of %d\n" % (self.mode, len(pred_idx)))
                    # log.write('Selection precision: %.3f | recall: %.3f | f1_score: %.3f\n' % (precision, recall, f1))

        else:
            feature = data.drop(['Label'], axis=1)

            if feature.isnull().any().any():
                # print("存在缺失值，使用中位数填充...")
                feature = feature.fillna(feature.median())

            # self.test_data = torch.tensor(data.drop(['Label'], axis=1).values)
            # self.test_labels = torch.tensor(data[['Label']].values)
            self.test_data = torch.tensor(feature.values)
            self.test_data = scaler.fit_transform(self.test_data)
            self.test_labels = torch.tensor(data[['Label']].values)

    def select_by_index(self, train_data, train_noisy_labels, confident, selected_index):
        selected_img = []
        selected_target = []
        selected_confident = []
        selected_idx = []
        for index in selected_index:
            # print(index)
            img = train_data[index]
            target = train_noisy_labels[index]
            con = confident[index]
            selected_img.append(img)
            selected_target.append(target)
            selected_confident.append(con)
            selected_idx.append(index)
            # exit()
        return selected_img, selected_target, selected_confident, selected_idx

    def __getitem__(self, index):
        """
        Args:
            index (int): Index

        Returns:
            tuple: (image, target) where target is index of the target class.
        """
        if self.train:
            if self.mode == 'label':
                img, target = self.train_data[index], self.noise_label[index]
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'unlabel':
                img, target = self.train_data[index], self.noise_label[index]
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)

                return img, target, index, self.noise_or_not_label[index], self.true_labels[index]
            if self.mode == 'warmup':
                img, target = self.train_data[index], self.train_noisy_labels[index]
                # img = Image.fromarray(img.numpy(), mode='L')
                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not[index], self.train_labels[index]
            if self.mode == 'eval_train':
                img, target = self.train_data[index], self.train_noisy_labels[index]

                # img = img.numpy()
                if self.transform is not None:
                    img = Image.fromarray(img.numpy(), mode='L')
                    img = self.transform(img)
                    # print(img.shape)
                if self.target_transform is not None:
                    target = self.target_transform(target)
                return img, target, index, self.noise_or_not[index], self.train_labels[index]
        else:
            img, target = self.test_data[index], self.test_labels[index]

            if self.transform is not None:
                img = Image.fromarray(img.numpy(), mode='L')
                img = self.transform(img)
                # print(img.shape)
            if self.target_transform is not None:
                target = self.target_transform(target)
            return img, target, index
        # doing this so that it is consistent with all other datasets
        # to return a PIL Image

    def __len__(self):
        if self.train:
            return len(self.train_data)
        else:
            return len(self.test_data)
