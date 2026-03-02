clc;
clear;
% 指定CSV文件路径
csvFile = 'train_set.csv';

% 使用readtable函数打开CSV文件并读取数据
data = readtable(csvFile);

%转换为数据和标签
X=data.text;
Y=data.label;
textData=X;
Features = calculateTFIDF(data.text);

targetSize = 2500  % 指定的目标文本大小

truncatedTextData = zeros(numel(textData),targetSize);  % 创建存储截断后文本的单元格数组
for i = 1:numel(textData)
 
    subElements = split(textData{i}, ' ');
    text = str2double(subElements);
    
    if length (text) > targetSize
        truncatedTextData(i,:) = text(1:targetSize);  % 截断文本为指定大小
    else 
        long=length(text);
        truncatedTextData(i,1:long) = text;  % 不需要截断的文本直接复制
    end
    i/200000
end

% 计算TF-IDF特征
function features = calculateTFIDF(data)
    documents = tokenizedDocument(data);
    bag = bagOfWords(documents);
    tf = tfidf(bag); 
    features=full(tf);
end

