function processedText = preprocessText(textData)
    % 将每个文本视为一个字符串，并使用空格进行分割得到数字列表
    textData = string(textData); % 将文本数据转换为字符串数组
    textData = split(textData); % 使用空格分割字符串，得到数字列表

    % 将处理后的文本返回
    processedText = textData;
end
