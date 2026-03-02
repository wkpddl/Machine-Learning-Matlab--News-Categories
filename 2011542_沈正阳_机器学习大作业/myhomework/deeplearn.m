clc;
clear;

% 导入数据
x = load('features.mat');
y = load('Y.mat');
trainFeatures=x.truncatedTextData(1:end,:);
%trainFeatures = x.Features(1:end, 1:50);
trainLabels = y.Y(1:end, :);

% 特征选择 - 方差选择
featureVar = var(trainFeatures);
varThreshold = 0.1;
selectedFeatures = trainFeatures(:, featureVar > varThreshold);

% 归一化
selectedFeatures = normalize(selectedFeatures, 'range');

% 划分训练集和测试集
splitRatio = 0.7;  % 训练集占总样本的比例
numSamples = size(selectedFeatures, 1);
splitIndex = round(splitRatio * numSamples);

trainFeatures1 = selectedFeatures(1:splitIndex, :);
trainLabels1 = trainLabels(1:splitIndex, :);

testFeatures = selectedFeatures(splitIndex+1:end, :);
testLabels = trainLabels(splitIndex+1:end, :);

% 转置数据，准备输入神经网络
trainInput = trainFeatures1';
trainTarget = dummyvar(grp2idx(trainLabels1)')';
testInput = testFeatures';
testTarget = testLabels';

% 创建并训练多层感知机
hiddenLayerSize = 50; % 设置隐藏层的神经元数量
net = patternnet(hiddenLayerSize);
%net.trainParam.showWindow = false; % 不显示训练窗口
net = train(net, trainInput, trainTarget);

% 在测试集上进行预测
predictions = net(testInput);
[~, predictedLabels] = max(predictions);

% 将预测结果转换为标签

% 计算准确率
accuracy = sum(predictedLabels == testLabels')/ numel(testLabels);
fprintf('准确率: %.2f%%\n', accuracy * 100);