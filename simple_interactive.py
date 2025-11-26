"""
Simple Interactive Event Recommender
====================================
Quick and easy event recommendations
"""

from event_recommender import EventRecommender


def main():
    # Initialize system
    print("\n" + "="*80)
    print("🎯 EVENT RECOMMENDATION SYSTEM".center(80))
    print("="*80)
    print("\n🚀 Initializing...")
    
    recommender = EventRecommender()
    print("\n✅ System ready!\n")
    
    # Main loop
    while True:
        print("="*80)
        
        # Get user interests
        interests = input("\n👉 Enter your interests (or 'quit' to exit): ").strip()
        
        if interests.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye! Happy event discovering! 🎉\n")
            break
        
        if not interests:
            print("⚠️  Please enter some interests.\n")
            continue
        
        # Get number of results
        try:
            num_input = input("📊 How many recommendations? [5]: ").strip()
            top_n = int(num_input) if num_input else 5
            top_n = max(1, min(20, top_n))  # Between 1 and 20
        except ValueError:
            top_n = 5
        
        # Get recommendations
        print(f"\n⏳ Finding top {top_n} events for you...\n")
        
        results = recommender.get_recommendations(interests, top_n=top_n)
        
        if len(results) == 0:
            print("❌ No matching events found. Try different keywords.\n")
            continue
        
        # Display results
        print("="*80)
        print(f"🎯 TOP {len(results)} RECOMMENDATIONS FOR: {interests}")
        print("="*80 + "\n")
        
        for idx, (_, event) in enumerate(results.iterrows(), 1):
            score_pct = event['relevance_percentage']
            
            # Color-code relevance
            if score_pct >= 50:
                emoji = "🟢"
            elif score_pct >= 30:
                emoji = "🟡"
            else:
                emoji = "🟠"
            
            print(f"{emoji} #{idx} - {event['event_name']}")
            print(f"   Relevance: {score_pct:.1f}% | Category: {event['category']} | Price: ${event['price']}")
            print(f"   Location: {event['location']}")
            print()
        
        print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!\n")
