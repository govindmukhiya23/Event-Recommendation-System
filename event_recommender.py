"""
Event Recommendation System
===========================
A content-based filtering system using TF-IDF and cosine similarity
to recommend events based on user interests.

Author: Event Recommendation System
Date: November 26, 2025
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')


class EventRecommender:
    """
    Event Recommendation System using Content-Based Filtering
    
    This system uses TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
    and cosine similarity to match user interests with relevant events.
    
    Attributes:
        events_df (pd.DataFrame): DataFrame containing event information
        tfidf_vectorizer (TfidfVectorizer): Fitted TF-IDF vectorizer
        event_vectors (sparse matrix): TF-IDF vectors for all events
    """
    
    def __init__(self):
        self.events_df = None
        self.tfidf_vectorizer = None
        self.event_vectors = None
        self._initialize_events()
        self._build_model()
    
    def _initialize_events(self):
        """Create the event dataset with diverse events across categories"""
        events_data = {
            'event_id': range(1, 21),
            'event_name': [
                'Tech Innovation Summit 2025',
                'Jazz Night Under the Stars',
                'AI & Machine Learning Workshop',
                'Gourmet Food Festival',
                'Marathon for Charity',
                'Classical Music Concert',
                'Startup Pitch Competition',
                'Photography Exhibition: Urban Life',
                'Yoga & Wellness Retreat',
                'Blockchain Conference',
                'Rock Band Live Performance',
                'Cooking Masterclass: Italian Cuisine',
                'Data Science Bootcamp',
                'Art Gallery Opening',
                'Cybersecurity Awareness Seminar',
                'Hip Hop Dance Battle',
                'Wine Tasting Evening',
                'Mobile App Development Workshop',
                'Theatre Performance: Shakespeare',
                'Fitness Boot Camp'
            ],
            'category': [
                'Technology', 'Music', 'Technology', 'Food & Drink', 'Sports',
                'Music', 'Business', 'Art', 'Health & Wellness', 'Technology',
                'Music', 'Food & Drink', 'Technology', 'Art', 'Technology',
                'Dance', 'Food & Drink', 'Technology', 'Arts & Culture', 'Sports'
            ],
            'description': [
                'Explore cutting-edge technology innovations, AI developments, and meet industry leaders in tech. Network with innovators and learn about emerging technologies.',
                'Enjoy an evening of smooth jazz music performed by renowned musicians in an outdoor setting with great ambiance.',
                'Comprehensive hands-on workshop on artificial intelligence and machine learning algorithms. Learn Python programming for AI applications.',
                'Discover culinary delights from around the world. Taste gourmet dishes prepared by celebrity chefs and learn cooking techniques.',
                'Join thousands of runners in a charity marathon supporting local communities. All fitness levels welcome.',
                'Experience timeless classical compositions performed by a world-class orchestra. Features works by Mozart and Beethoven.',
                'Watch innovative startups present their business ideas to investors. Learn entrepreneurship strategies and network with founders.',
                'Contemporary photography exhibition showcasing urban landscapes and street photography from emerging artists.',
                'Relax and rejuvenate with guided yoga sessions, meditation, and wellness activities in a peaceful natural environment.',
                'Deep dive into blockchain technology, cryptocurrency, and decentralized applications. Network with blockchain developers.',
                'High-energy rock concert featuring popular bands. Great music, amazing atmosphere, and unforgettable experience.',
                'Learn authentic Italian cooking techniques from expert chefs. Make pasta, risotto, and traditional Italian desserts.',
                'Intensive training program covering data analysis, machine learning, and statistical modeling using Python and R.',
                'Contemporary art exhibition featuring paintings, sculptures, and mixed media from local and international artists.',
                'Learn about cybersecurity threats, best practices for data protection, and ethical hacking techniques.',
                'Competitive dance event showcasing talented hip hop dancers. High-energy performances and street dance culture.',
                'Sample premium wines from renowned vineyards. Learn wine pairing techniques from expert sommeliers.',
                'Learn to build mobile applications for iOS and Android. Hands-on workshop covering React Native and Flutter.',
                'Classic Shakespearean drama performed by acclaimed theatre company. Dramatic storytelling and powerful performances.',
                'Intense outdoor fitness training program. Improve strength, endurance, and overall fitness with expert trainers.'
            ],
            'location': [
                'Convention Center', 'City Park', 'Tech Hub', 'Downtown Square', 'City Stadium',
                'Concert Hall', 'Business District', 'Art Museum', 'Wellness Center', 'Conference Center',
                'Arena', 'Culinary Institute', 'University Campus', 'Gallery District', 'Tech Campus',
                'Dance Studio', 'Vineyard Estate', 'Innovation Lab', 'Theatre House', 'Sports Complex'
            ],
            'price': [150, 50, 200, 75, 30, 80, 100, 25, 120, 180, 60, 90, 250, 15, 0, 40, 85, 175, 70, 45],
            'tags': [
                'technology innovation AI software digital startup',
                'jazz music live performance outdoor entertainment',
                'artificial intelligence machine learning python programming workshop',
                'food gourmet cooking culinary chef restaurant',
                'running marathon fitness sports charity health',
                'classical music orchestra concert performance',
                'startup business entrepreneurship pitch investment',
                'photography art exhibition urban contemporary',
                'yoga wellness meditation health relaxation fitness',
                'blockchain cryptocurrency technology programming development',
                'rock music concert live band entertainment',
                'cooking italian cuisine food culinary chef',
                'data science analytics machine learning python programming',
                'art painting sculpture exhibition gallery contemporary',
                'cybersecurity technology programming security hacking',
                'dance hip hop performance competition entertainment',
                'wine tasting food drink vineyard sommelier',
                'mobile app development programming technology workshop',
                'theatre drama shakespeare performance arts culture',
                'fitness training sports exercise health bootcamp'
            ]
        }
        
        self.events_df = pd.DataFrame(events_data)
        
        # Combine all text fields for content-based filtering
        self.events_df['content'] = (
            self.events_df['event_name'] + ' ' +
            self.events_df['category'] + ' ' +
            self.events_df['description'] + ' ' +
            self.events_df['tags']
        )
        
        print(f"✅ Loaded {len(self.events_df)} events across {self.events_df['category'].nunique()} categories")
    
    def _build_model(self):
        """
        Build the TF-IDF model and vectorize all events
        
        TF-IDF Algorithm:
        -----------------
        1. Term Frequency (TF): How often a word appears in a document
           TF(t,d) = count(t in d) / total terms in d
        
        2. Inverse Document Frequency (IDF): How rare/common a word is
           IDF(t) = log(N / df(t))
           where N = total documents, df(t) = documents containing term t
        
        3. TF-IDF Score: TF(t,d) × IDF(t)
           - High score: Word is frequent in document but rare overall
           - Low score: Word is common across all documents
        """
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words='english',      # Remove common words like 'the', 'is', 'at'
            max_features=500,           # Keep top 500 most important words
            ngram_range=(1, 2),         # Consider single words and word pairs
            min_df=1,                   # Minimum document frequency
            max_df=0.8                  # Ignore words that appear in >80% of docs
        )
        
        # Transform event content to TF-IDF vectors
        self.event_vectors = self.tfidf_vectorizer.fit_transform(self.events_df['content'])
        
        print(f"✅ TF-IDF model built with {len(self.tfidf_vectorizer.get_feature_names_out())} features")
    
    def calculate_similarity(self, user_interests: str) -> np.ndarray:
        """
        Calculate cosine similarity between user interests and all events
        
        Cosine Similarity:
        -----------------
        Measures the cosine of the angle between two vectors in multi-dimensional space.
        
        Formula: cos(θ) = (A · B) / (||A|| × ||B||)
        
        Where:
        - A · B = dot product of vectors A and B
        - ||A|| = magnitude (Euclidean norm) of vector A
        - ||B|| = magnitude (Euclidean norm) of vector B
        
        Properties:
        - Range: 0 to 1 (for TF-IDF vectors, which are non-negative)
        - 1.0 = Perfect match (vectors point in same direction)
        - 0.0 = No similarity (vectors are orthogonal)
        - 0.5 = 50% similarity
        
        Args:
            user_interests (str): User's interests as a text string
        
        Returns:
            np.ndarray: Array of similarity scores for each event
        """
        # Transform user interests to TF-IDF vector using the same vocabulary
        user_vector = self.tfidf_vectorizer.transform([user_interests])
        
        # Calculate cosine similarity
        # This computes dot product and normalizes by vector magnitudes
        similarities = cosine_similarity(user_vector, self.event_vectors).flatten()
        
        return similarities
    
    def get_recommendations(
        self, 
        user_interests: str, 
        top_n: int = 5,
        min_score: float = 0.0
    ) -> pd.DataFrame:
        """
        Get top N event recommendations based on user interests
        
        Ranking Logic:
        -------------
        1. Convert user interests to TF-IDF vector
        2. Calculate cosine similarity with all events
        3. Sort events by similarity score (descending)
        4. Filter by minimum score threshold
        5. Return top N results
        
        Args:
            user_interests (str): User's interests (keywords or description)
            top_n (int): Number of recommendations to return
            min_score (float): Minimum similarity score threshold (0-1)
        
        Returns:
            pd.DataFrame: Top recommended events with similarity scores
        """
        # Calculate similarity scores
        similarity_scores = self.calculate_similarity(user_interests)
        
        # Create results dataframe
        results_df = self.events_df.copy()
        results_df['similarity_score'] = similarity_scores
        results_df['relevance_percentage'] = (similarity_scores * 100).round(2)
        
        # Filter by minimum score and sort
        results_df = results_df[results_df['similarity_score'] >= min_score]
        results_df = results_df.sort_values('similarity_score', ascending=False)
        
        # Return top N
        return results_df.head(top_n)
    
    def display_recommendations(
        self, 
        user_interests: str, 
        top_n: int = 5,
        show_details: bool = True
    ):
        """
        Display recommendations in a formatted manner
        
        Args:
            user_interests (str): User's interests
            top_n (int): Number of recommendations to show
            show_details (bool): Whether to show detailed descriptions
        """
        recommendations = self.get_recommendations(user_interests, top_n)
        
        if len(recommendations) == 0:
            print("❌ No recommendations found matching your interests.")
            print("💡 Try using different keywords or broaden your interests.")
            return
        
        print("\n" + "="*90)
        print(f"🎯 TOP {top_n} EVENT RECOMMENDATIONS".center(90))
        print("="*90)
        print(f"\n👤 User Interests: {user_interests}")
        print(f"📊 Found {len(recommendations)} relevant events\n")
        
        for idx, (_, event) in enumerate(recommendations.iterrows(), 1):
            print(f"\n{'─'*90}")
            print(f"#{idx} - {event['event_name']}")
            print(f"{'─'*90}")
            print(f"📊 Relevance Score: {event['similarity_score']:.4f} ({event['relevance_percentage']:.2f}%)")
            print(f"🏷️  Category: {event['category']}")
            print(f"📍 Location: {event['location']}")
            print(f"💰 Price: ${event['price']}")
            
            if show_details:
                print(f"📝 Description: {event['description'][:200]}...")
        
        print("\n" + "="*90)
        
        # Show score distribution
        print(f"\n📈 Score Statistics:")
        print(f"   Highest: {recommendations['similarity_score'].max():.4f}")
        print(f"   Lowest:  {recommendations['similarity_score'].min():.4f}")
        print(f"   Average: {recommendations['similarity_score'].mean():.4f}")
        print(f"   Range:   {recommendations['similarity_score'].max() - recommendations['similarity_score'].min():.4f}")
    
    def explain_recommendation(self, event_id: int, user_interests: str):
        """
        Explain why a specific event was recommended
        
        Args:
            event_id (int): ID of the event to explain
            user_interests (str): User's interests
        """
        event = self.events_df[self.events_df['event_id'] == event_id].iloc[0]
        
        # Get TF-IDF vectors
        user_vector = self.tfidf_vectorizer.transform([user_interests])
        event_vector = self.event_vectors[event_id - 1]
        
        # Calculate similarity
        similarity = cosine_similarity(user_vector, event_vector)[0][0]
        
        # Get feature names and scores
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        user_scores = user_vector.toarray()[0]
        event_scores = event_vector.toarray()[0]
        
        # Find matching terms
        matching_terms = []
        for i, (user_score, event_score) in enumerate(zip(user_scores, event_scores)):
            if user_score > 0 and event_score > 0:
                combined_score = user_score * event_score
                matching_terms.append((feature_names[i], combined_score))
        
        # Sort by combined score
        matching_terms.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n{'='*90}")
        print(f"🔍 RECOMMENDATION EXPLANATION".center(90))
        print(f"{'='*90}\n")
        print(f"Event: {event['event_name']}")
        print(f"Overall Similarity Score: {similarity:.4f} ({similarity*100:.2f}%)\n")
        
        if matching_terms:
            print(f"🎯 Top Matching Keywords:")
            for term, score in matching_terms[:10]:
                print(f"   • '{term}' - contribution: {score:.4f}")
        else:
            print("⚠️  No strong keyword matches found")
        
        print(f"\n{'='*90}")
    
    def get_all_events(self) -> pd.DataFrame:
        """Return all events in the dataset"""
        return self.events_df[['event_id', 'event_name', 'category', 'location', 'price']].copy()
    
    def get_categories(self) -> List[str]:
        """Return all unique event categories"""
        return sorted(self.events_df['category'].unique().tolist())


def main():
    """
    Main function demonstrating the Event Recommendation System
    """
    print("\n" + "="*90)
    print("EVENT RECOMMENDATION SYSTEM".center(90))
    print("Content-Based Filtering using TF-IDF & Cosine Similarity".center(90))
    print("="*90 + "\n")
    
    # Initialize recommender
    print("🚀 Initializing recommendation system...")
    recommender = EventRecommender()
    
    # Example user profiles
    user_profiles = {
        'Tech Enthusiast': 'artificial intelligence machine learning programming technology software development coding python blockchain data science',
        'Music Lover': 'music concert jazz rock classical live performance band entertainment',
        'Foodie': 'food cooking culinary gourmet chef restaurant wine tasting cuisine',
        'Fitness Fan': 'fitness sports running yoga health wellness exercise training marathon',
        'Art & Culture': 'art photography exhibition gallery painting theatre drama culture'
    }
    
    # Test with different profiles
    print("\n" + "🎭 TESTING WITH SAMPLE USER PROFILES ".center(90, "="))
    
    for profile_name, interests in user_profiles.items():
        print(f"\n\n{'='*90}")
        print(f"Profile: {profile_name}")
        print(f"{'='*90}")
        recommender.display_recommendations(interests, top_n=3, show_details=False)
    
    # Interactive example
    print("\n\n" + "="*90)
    print("💡 INTERACTIVE EXAMPLE".center(90))
    print("="*90)
    
    custom_interests = "python programming workshops learning technology innovation"
    print(f"\n🎯 Custom Search: '{custom_interests}'")
    recommender.display_recommendations(custom_interests, top_n=5, show_details=True)
    
    # Show explanation for top recommendation
    top_event_id = recommender.get_recommendations(custom_interests, top_n=1).iloc[0]['event_id']
    recommender.explain_recommendation(int(top_event_id), custom_interests)
    
    # Show all categories
    print("\n\n" + "="*90)
    print("📚 AVAILABLE EVENT CATEGORIES".center(90))
    print("="*90)
    categories = recommender.get_categories()
    print(f"\n{', '.join(categories)}")
    
    print("\n\n✅ System demonstration complete!")
    print("\n💡 To use this system:")
    print("   1. Create an EventRecommender instance")
    print("   2. Call get_recommendations() with your interests")
    print("   3. Get personalized event suggestions!")


if __name__ == "__main__":
    main()
