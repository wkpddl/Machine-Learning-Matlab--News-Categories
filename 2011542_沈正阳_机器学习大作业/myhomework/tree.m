clc;
clear;

% 导入数据和标签
x = load('features.mat');
y = load('Y.mat');
z=load('gbt.mat');
trainFeatures = x.Features(1:end, 1:2000);
trainLabels = y.Y(1:end, :);
gbt=z.gbt;

% 划分训练集和测试集
splitRatio = 0.7;  % 训练集占总样本的比例
numSamples = size(trainFeatures, 1);
splitIndex = round(splitRatio * numSamples);

trainData = trainFeatures(1:splitIndex, :);
trainTarget = trainLabels(1:splitIndex, :);
testData = trainFeatures(splitIndex+1:end, :);
testTarget = trainLabels(splitIndex+1:end, :);

% 创建梯度提升树分类器
%{
numTrees = 100; % 决策树的数量
gbt = fitensemble(trainData, trainTarget, 'Bag', numTrees, 'Tree', 'Type', 'classification');

save('gbt.mat', 'gbt');
%}

% 进行预测
predictions = predict(gbt, testData);

% 将预测结果转换为标签
predictedLabels = str2double(predictions);

% 计算准确率
accuracy = sum(predictions  == testTarget) / numel(testTarget);
fprintf('准确率: %.2f%%\n', accuracy * 100);
