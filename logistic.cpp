#include <bits/stdc++.h>
using namespace std;

// Sigmoid function
double sigmoid(double z){
    return 1.0 /(1.0 +exp(-z));
}

// Tokenize string into words (simple tokenizer)
vector<string> tokenize(string text){
    vector<string> tokens;
    stringstream ss(text);
    string word;
    while(ss >>word){
        transform(word.begin(),word.end(),word.begin(),::tolower);  // Convert to lowercase
        word.erase(remove_if(word.begin(), word.end(),::ispunct), word.end());  // Remove punctuation
        if (!word.empty()) tokens.push_back(word);
    }
    return tokens;
}

// Build vocabulary from documents to limit feature space
set<string> build_vocabulary(vector<string> &documents, int max_features= 2000){
    map<string,int> word_counts;
    
    // Count all words in all documents
    for(const string &doc : documents){
        vector<string> words=tokenize(doc);
        for(const string &word :words){
            word_counts[word]++;
        }
    }
    
    // Sort words by frequency
    vector<pair<string,int>> sorted_words;
    for(const auto &pair: word_counts){
        sorted_words.push_back(pair);
    }
    
    sort(sorted_words.begin(),sorted_words.end(), 
         [](const pair<string, int> &a, const pair<string, int> &b) {
             return a.second > b.second;
         });
    
    // Take top max_features words
    set<string> vocabulary;
    for(int i=0; i<min(max_features,(int)sorted_words.size());i++) {
        vocabulary.insert(sorted_words[i].first);
    }
    return vocabulary;
}

// Compute TF-IDF with limited vocabulary :: term freq , inverse doc freq
vector<vector<double>> compute_tfidf_features(vector<string> &documents, set<string> &vocabulary) {
    int N=documents.size();
    map<string,int> df;  // Document frequency
    // Calculate document frequency
    for (const string &doc :documents){
        vector<string> words= tokenize(doc);
        set<string> unique_words(words.begin(), words.end());
        for(const string &word : unique_words){
            if(vocabulary.find(word) != vocabulary.end()){
                df[word]++;
            }
        }
    }
    
    // Create feature matrix
    vector<vector<double>> features(N,vector<double>(vocabulary.size(), 0.0));
    vector<string> vocab_vector(vocabulary.begin(),vocabulary.end());
    
    for(int i=0;i<N;i++){
        vector<string> words=tokenize(documents[i]);
        map<string,int> tf;
        
        // Calculate term frequency
        for(const string &word:words){
            if(vocabulary.find(word)!=vocabulary.end()) {
                tf[word]++;
            }
        }
        
        // Calculate TF-IDF for each word in vocabulary
        for(int j=0;j<(int)vocab_vector.size();j++){
            string word=vocab_vector[j];
            if(tf.find(word) !=tf.end()){
                double tf_val=(double)tf[word];
                double idf_val=log((double)N /(df[word] +1));
                features[i][j]=tf_val*idf_val;
            }
        }
    }
    
    return features;
}

// Logistic Regression Class
class LogisticRegression {
public:
    vector<double> weights;
    double bias;
    double learning_rate;
    int epochs;

    LogisticRegression(int num_features,double lr = 0.1,int epochs = 500) {
        this->learning_rate=lr;
        this->epochs=epochs;
        weights.assign(num_features, 0);
        bias=0;
    }

    void train(vector<vector<double>> &X, vector<int> &y) {
        int m=X.size();
        int n=X[0].size();
        
        // Print training progress
        cout << "Training on " << m <<" samples with " << n << " features"<< endl;
        cout << "Epochs: "<< epochs << ", Learning rate: "<< learning_rate <<endl;
        
        for(int epoch = 0;epoch<epochs;epoch++) {
            vector<double> gradients(n, 0);
            double bias_gradient=0;

            for(int i=0;i<m;i++){
                double linear_model=bias;
                for(int j=0;j<n;j++) linear_model+=weights[j]*X[i][j];
                
                double pred=sigmoid(linear_model);
                double error=pred-y[i];

                for(int j=0;j<n;j++)gradients[j]+=error*X[i][j];
                bias_gradient+=error;
            }

            for(int j=0;j<n;j++) weights[j]-=learning_rate*(gradients[j]/m);
            bias-=learning_rate*(bias_gradient/m);
            
            // Print progress every 10 epochs
            if(epoch%100==0){
                cout << "Epoch " << epoch << "/" << epochs << " completed" << endl;
            }
        }
        
        cout << "Training completed" << endl;
    }

    vector<int> predict(vector<vector<double>> &X) {
        vector<int> predictions;
        for(const auto &x : X){
            double linear_model=bias;
            for(size_t j = 0;j<x.size();j++) linear_model+=weights[j]*x[j];

            predictions.push_back(sigmoid(linear_model)>=0.5?1:0);
        }
        return predictions;
    }
};

// Evaluate Model: Accuracy, Precision, Recall, F1-Score
void evaluate(vector<int> &y_true,vector<int> &y_pred){
    int TP=0,TN=0,FP=0,FN=0;
    for(size_t i=0;i<y_true.size();i++){
        if(y_true[i]==1&&y_pred[i]==1)TP++;
        else if(y_true[i]==0&&y_pred[i]==0)TN++;
        else if(y_true[i]==0&&y_pred[i]==1)FP++;
        else if(y_true[i]==1&&y_pred[i]==0)FN++;
    }

    double accuracy=(TP+TN)/(double)(TP+TN+FP+FN);
    double precision=TP/(double)(TP+FP+1e-9);
    double recall=TP/(double)(TP+FN+1e-9);
    double f1_score=2*(precision*recall)/(precision+recall+1e-9);

    cout << "Accuracy: " << accuracy << "\n";
    cout << "Precision: " << precision << "\n";
    cout << "Recall: " << recall << "\n";
    cout << "F1-score: " << f1_score << "\n";
}

// Main function
int main() {

    cout << "Starting spam classification program" << endl;
    ifstream file("spam.csv");
    if(!file.is_open()){
        cerr <<"Error: Could not open spam.csv file" << endl;
        return 1;
    }
    
    vector<string>messages;
    vector<int>labels;
    
    cout <<"Reading data from spam.csv" << endl;

    string line,label,message;
    getline(file,line);// Skip header if present
    
    int count=0;
    while(getline(file,line)){
        stringstream ss(line);
        getline(ss,label,',');  // Extract label
        getline(ss,message);  // Extract message

        if(label=="spam") labels.push_back(1);
        else labels.push_back(0);

        messages.push_back(message);
        count++;
        if(count%1000==0){
            cout << "Read " << count << " messages" << endl;
        }
    }
    file.close();
    
    cout << "Total messages read: " << messages.size() << endl;
    
    // Build vocabulary (limit to 5000 most frequent words)
    cout <<"Building vocabulary"<<endl;
    set<string> vocabulary=build_vocabulary(messages,2000);
    cout<<"Vocabulary size: "<<vocabulary.size()<<endl;
    
    // Compute TF-IDF features with limited vocabulary
    cout<<"Computing TF-IDF features"<<endl;
    vector<vector<double>>X=compute_tfidf_features(messages,vocabulary);
    cout <<"Feature matrix dimensions: "<<X.size()<<" x "<<X[0].size()<<endl;

    // Train-Test Split (75% train, 25% test)
    cout <<"Splitting data into train and test sets"<< endl;
    int train_size=(int)(0.75*X.size());
    vector<vector<double>>X_train(X.begin(),X.begin()+train_size);
    vector<vector<double>>X_test(X.begin()+train_size,X.end());
    vector<int> y_train(labels.begin(),labels.begin()+train_size);
    vector<int> y_test(labels.begin()+train_size,labels.end());
    
    cout << "Train set size: " << X_train.size()<<endl;
    cout << "Test set size: " <<X_test.size()<<endl;

    // Train Logistic Regression Model (reduced epochs)
    cout<<"Training logistic regression model"<<endl;
    LogisticRegression model(X_train[0].size(),0.1, 500);
    model.train(X_train, y_train);

    // Predict on Test Data
    cout<<"Making predictions on test data" << endl;
    vector<int> y_pred=model.predict(X_test);

    // Evaluate Performance
    cout<<"Evaluating model performance:" << endl;
    evaluate(y_test, y_pred);

    cout<<"Program completed successfully" << endl;
    return 0;
}