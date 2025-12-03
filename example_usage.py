from qa_system import SimpleQASystem
import json

def main():
    print("🚀 Dense Retriever + Simple QA System Demo")
    print("=" * 50)
    
    # Initialize QA System
    print("📖 Initializing QA System...")
    qa_system = SimpleQASystem(
        model_name="all-MiniLM-L6-v2",
        index_type="cosine",
        similarity_metric="cosine"
    )
    
    # Sample documents about AI and Machine Learning
    documents = [
        """
        Machine Learning is a subset of artificial intelligence that enables computers to learn and improve from experience without being explicitly programmed. It focuses on the development of computer programs that can access data and use it to learn for themselves. The process begins with observations or data, such as examples, direct experience, or instruction, to look for patterns in data and make better decisions in the future.
        """,
        
        """
        Deep Learning is a machine learning technique that teaches computers to do what comes naturally to humans: learn by example. Deep learning is a key technology behind driverless cars, enabling them to recognize a stop sign or to distinguish a pedestrian from a lamppost. It uses neural networks with multiple layers (hence "deep") to progressively extract higher-level features from raw input.
        """,
        
        """
        Natural Language Processing (NLP) is a branch of artificial intelligence that helps computers understand, interpret and manipulate human language. NLP draws from many disciplines, including computer science and computational linguistics, to help computers understand human language in a valuable way. Applications include language translation, sentiment analysis, and chatbots.
        """,
        
        """
        Computer Vision is a field of artificial intelligence that trains computers to interpret and understand the visual world. Using digital images from cameras and videos and deep learning models, machines can accurately identify and classify objects and then react to what they "see." Applications include autonomous vehicles, medical imaging, and security systems.
        """,
        
        """
        Reinforcement Learning is an area of machine learning concerned with how software agents ought to take actions in an environment to maximize some notion of cumulative reward. It is employed by various software and machines to find the best possible behavior or path it should take in a specific situation. Q-learning and policy gradient methods are popular approaches.
        """
    ]
    
    doc_ids = ["ml_intro", "deep_learning", "nlp", "computer_vision", "reinforcement_learning"]
    
    # Add documents to the system
    print("📚 Adding documents to the system...")
    qa_system.add_documents(
        documents=documents,
        doc_ids=doc_ids,
        chunking_strategy="semantic",
        max_chunk_size=300
    )
    
    # Display system statistics
    print("\n📊 System Statistics:")
    stats = qa_system.get_system_stats()
    for key, value in stats.items():
        print(f"  • {key}: {value}")
    
    # Test questions
    questions = [
        "What is machine learning?",
        "How does deep learning work?",
        "What are applications of computer vision?",
        "What is reinforcement learning used for?",
        "How is NLP related to artificial intelligence?",
        "What makes deep learning different from traditional machine learning?",
        "Can you explain Q-learning?",
        "What are neural networks?"
    ]
    
    print("\n🤖 Testing Question Answering:")
    print("=" * 50)
    
    # Answer questions using different strategies
    for i, question in enumerate(questions):
        print(f"\n❓ Question {i+1}: {question}")
        
        # Get answer using extractive strategy
        result = qa_system.answer_question(
            question=question,
            k=3,
            answer_strategy="extractive"
        )
        
        print(f"📝 Answer: {result['answer']}")
        print(f"🎯 Confidence: {result['confidence']:.2f}")
        print(f"📄 Supporting Evidence ({len(result['supporting_evidence'])} chunks):")
        
        for j, evidence in enumerate(result['supporting_evidence'][:2]):  # Show top 2
            print(f"  {j+1}. Score: {evidence['score']:.3f} | Doc: {evidence['doc_id']}")
            print(f"     {evidence['text'][:100]}...")
    
    # Demonstrate different chunking strategies
    print("\n🔧 Testing Different Chunking Strategies:")
    print("=" * 50)
    
    test_doc = """
    Artificial Intelligence is transforming every industry. Machine learning algorithms can process vast amounts of data. Deep learning networks simulate human brain functions. Natural language processing enables human-computer communication. Computer vision gives machines the ability to see and interpret visual information. These technologies work together to create intelligent systems.
    """
    
    # Test different chunking strategies
    chunking_strategies = [
        ("semantic", {"max_chunk_size": 100}),
        ("sentence_level", {"max_sentences": 2}),
        ("sliding_window", {"window_size": 50, "overlap": 10}),
        ("paragraph_level", {})
    ]
    
    for strategy, kwargs in chunking_strategies:
        print(f"\n📝 Testing {strategy} chunking:")
        
        # Create a new QA system for each strategy
        test_qa = SimpleQASystem()
        test_qa.add_documents([test_doc], ["test_doc"], strategy, **kwargs)
        
        test_result = test_qa.answer_question("What is artificial intelligence?", k=2)
        print(f"  Answer: {test_result['answer'][:100]}...")
        print(f"  Chunks retrieved: {len(test_result['supporting_evidence'])}")
    
    # Demonstrate saving and loading
    print("\n💾 Testing Save/Load Functionality:")
    print("=" * 50)
    
    # Save the system
    save_path = "qa_system_demo"
    qa_system.save_system(save_path)
    print(f"✅ System saved to {save_path}")
    
    # Create new system and load
    new_qa_system = SimpleQASystem()
    new_qa_system.load_system(save_path)
    print("✅ System loaded successfully")
    
    # Test that loaded system works
    test_question = "What is deep learning?"
    loaded_result = new_qa_system.answer_question(test_question)
    print(f"🧪 Test question: {test_question}")
    print(f"📝 Loaded system answer: {loaded_result['answer'][:100]}...")
    
    print("\n🎉 Demo completed successfully!")

if __name__ == "__main__":
    main()