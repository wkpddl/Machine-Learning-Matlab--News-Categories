clc;
clear;
x=load('matlab.mat');
y=load('Y.mat');
trainFeatures=x.truncatedTextData(1:end,:);
%trainFeatures=x.Features(1:end,1:2000);
trainLabels=y.Y(1:end,:);

labels=trainLabels;
% 计算特征的方差
[coeff, features, ~, ~, explained] = pca(trainFeatures);
featureVar = var(features(:,1:40));

% 设置方差阈值，根据需要进行调整
varThreshold = 0.1;

% 根据方差阈值进行特征选择
selectedFeatures1 = features(:, featureVar > varThreshold);

selectedFeatures = normalize(selectedFeatures1, 'range');
% 划分训练集和测试集
splitRatio = 0.7;  % 训练集占总样本的比例
numSamples = size(selectedFeatures, 1);
splitIndex = round(splitRatio * numSamples);

trainFeatures1 = selectedFeatures(1:splitIndex, :);
trainLabels1 = labels(1:splitIndex);

testFeatures = selectedFeatures(splitIndex+1:end, :);
testLabels = labels(splitIndex+1:end);

% 3. 创建朴素贝叶斯分类器/svm
mychose=2;
if(mychose==1)
myml = fitcecoc(trainFeatures1, trainLabels1);%svm
%m1=load("myml.mat");
%myml=m1.myml;
predictions = predict(myml, testFeatures);
else
myml1 = fitcnb(trainFeatures1, trainLabels1);%朴素贝叶斯分类器
%m2=load("myml1.mat");
%myml1=m2.myml1;
predictions = predict(myml1, testFeatures);
end





% 7. 评估结果
accuracy = sum(predictions == testLabels) / numel(testLabels);
disp(['准确率：', num2str(accuracy)]);


%save('bestClassifier.mat', 'nbClassifier');