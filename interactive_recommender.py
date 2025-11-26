"""
Interactive Event Recommendation System
========================================
Get personalized event recommendations based on your interests!
"""

from event_recommender import EventRecommender
import sys


def print_header():
    """Print welcome header"""
    print("\n" + "="*80)
    print("🎯 INTERACTIVE EVENT RECOMMENDATION SYSTEM".center(80))
    print("="*80)
    print("\nWelcome! This system will recommend events based on your interests.")
    print("Simply tell us what you're interested in, and we'll find the best matches!\n")


def get_user_input():
    """Get interests from user"""
    print("="*80)
    print("📝 Tell us about your interests:")
    print("="*80)
    print("\nExamples:")
    print("  • 'artificial intelligence machine learning programming'")
    print("  • 'music concerts jazz rock live performance'")
    print("  • 'cooking food wine culinary gourmet'")
    print("  • 'yoga fitness sports health wellness'")
    print("  • 'art photography painting exhibition'\n")
    
    interests = input("👉 Your interests: ").strip()
    
    if not interests:
        print("\n⚠️  No interests provided. Using default: 'technology programming'")
        interests = "technology programming"
    
    return interests


def get_number_of_recommendations():
    """Get how many recommendations user wants"""
    while True:
        try:
            num = input("\n📊 How many recommendations do you want? (1-20) [default: 5]: ").strip()
            if not num:
                return 5
            num = int(num)
            if 1 <= num <= 20:
                return num
            else:
                print("⚠️  Please enter a number between 1 and 20.")
        except ValueError:
            print("⚠️  Please enter a valid number.")


def get_filters(recommender):
    """Ask if user wants to apply filters"""
    print("\n" + "="*80)
    print("🔍 OPTIONAL FILTERS")
    print("="*80)
    
    filters = {}
    
    # Price filter
    price_filter = input("\n💰 Maximum price? (Enter to skip): $").strip()
    if price_filter:
        try:
            filters['max_price'] = float(price_filter)
        except ValueError:
            print("⚠️  Invalid price, skipping filter.")
    
    # Category filter
    categories = recommender.get_categories()
    print(f"\n🏷️  Available categories: {', '.join(categories)}")
    category_filter = input("   Filter by category? (Enter to skip): ").strip()
    if category_filter:
        matching_cats = [cat for cat in categories if category_filter.lower() in cat.lower()]
        if matching_cats:
            filters['category'] = matching_cats[0]
            print(f"   ✓ Filtering by: {matching_cats[0]}")
        else:
            print("   ⚠️  Category not found, skipping filter.")
    
    # Minimum score filter
    score_filter = input("\n📈 Minimum relevance score? (0.0-1.0, Enter to skip): ").strip()
    if score_filter:
        try:
            score = float(score_filter)
            if 0 <= score <= 1:
                filters['min_score'] = score
            else:
                print("⚠️  Score must be between 0 and 1, skipping filter.")
        except ValueError:
            print("⚠️  Invalid score, skipping filter.")
    
    return filters


def apply_filters(results, filters):
    """Apply user-specified filters to results"""
    if 'max_price' in filters:
        results = results[results['price'] <= filters['max_price']]
        print(f"   ✓ Filtered by price: ≤ ${filters['max_price']}")
    
    if 'category' in filters:
        results = results[results['category'] == filters['category']]
        print(f"   ✓ Filtered by category: {filters['category']}")
    
    return results


def display_results(results, interests, filters):
    """Display recommendations in a nice format"""
    print("\n" + "="*80)
    print("🎯 YOUR PERSONALIZED RECOMMENDATIONS".center(80))
    print("="*80)
    
    print(f"\n👤 Your Interests: {interests}")
    
    if filters:
        print(f"🔍 Active Filters: ", end="")
        filter_strs = []
        if 'max_price' in filters:
            filter_strs.append(f"Price ≤ ${filters['max_price']}")
        if 'category' in filters:
            filter_strs.append(f"Category: {filters['category']}")
        if 'min_score' in filters:
            filter_strs.append(f"Score ≥ {filters['min_score']}")
        print(", ".join(filter_strs))
    
    print(f"\n📊 Found {len(results)} matching events\n")
    
    if len(results) == 0:
        print("❌ No events match your criteria.")
        print("💡 Try:")
        print("   • Using different keywords")
        print("   • Removing some filters")
        print("   • Broadening your interests")
        return
    
    for idx, (_, event) in enumerate(results.iterrows(), 1):
        print(f"\n{'─'*80}")
        print(f"#{idx} - {event['event_name']}")
        print(f"{'─'*80}")
        print(f"📊 Relevance: {event['similarity_score']:.4f} ({event['relevance_percentage']:.1f}%)")
        print(f"🏷️  Category: {event['category']}")
        print(f"📍 Location: {event['location']}")
        print(f"💰 Price: ${event['price']}")
        print(f"📝 {event['description'][:150]}...")
    
    print("\n" + "="*80)
    
    # Show statistics
    if len(results) > 0:
        print(f"\n📈 Relevance Statistics:")
        print(f"   Highest: {results['similarity_score'].max():.4f} ({results['relevance_percentage'].max():.1f}%)")
        print(f"   Lowest:  {results['similarity_score'].min():.4f} ({results['relevance_percentage'].min():.1f}%)")
        print(f"   Average: {results['similarity_score'].mean():.4f} ({results['relevance_percentage'].mean():.1f}%)")


def ask_for_explanation(results, recommender, interests):
    """Ask if user wants explanation for any event"""
    if len(results) == 0:
        return
    
    print("\n" + "="*80)
    explain = input("\n🔍 Want to see why an event was recommended? (y/n): ").strip().lower()
    
    if explain == 'y':
        event_num = input(f"   Enter event number (1-{len(results)}): ").strip()
        try:
            event_num = int(event_num)
            if 1 <= event_num <= len(results):
                event_id = results.iloc[event_num - 1]['event_id']
                print()
                recommender.explain_recommendation(int(event_id), interests)
            else:
                print(f"   ⚠️  Please enter a number between 1 and {len(results)}")
        except ValueError:
            print("   ⚠️  Invalid number")


def ask_to_continue():
    """Ask if user wants to search again"""
    print("\n" + "="*80)
    again = input("🔄 Search again? (y/n): ").strip().lower()
    return again == 'y'


def show_all_events(recommender):
    """Show all available events"""
    print("\n" + "="*80)
    print("📚 ALL AVAILABLE EVENTS".center(80))
    print("="*80 + "\n")
    
    all_events = recommender.get_all_events()
    for _, event in all_events.iterrows():
        print(f"{event['event_id']:2d}. {event['event_name']:40s} | {event['category']:20s} | ${event['price']:3.0f}")


def main():
    """Main interactive loop"""
    print_header()
    
    # Initialize recommender
    print("🚀 Initializing recommendation system...")
    recommender = EventRecommender()
    print()
    
    # Option to see all events first
    see_all = input("📚 Would you like to see all available events first? (y/n): ").strip().lower()
    if see_all == 'y':
        show_all_events(recommender)
    
    # Main loop
    while True:
        # Get user input
        interests = get_user_input()
        top_n = get_number_of_recommendations()
        
        # Ask about filters
        apply_filters_option = input("\n🔍 Apply filters? (y/n) [n]: ").strip().lower()
        if apply_filters_option == 'y':
            filters = get_filters(recommender)
        else:
            filters = {}
        
        # Get recommendations
        print("\n⏳ Finding best matches...")
        
        min_score = filters.pop('min_score', 0.0)
        results = recommender.get_recommendations(interests, top_n=50, min_score=min_score)
        
        # Apply additional filters
        if filters:
            results = apply_filters(results, filters)
        
        # Limit to requested number
        results = results.head(top_n)
        
        # Display results
        display_results(results, interests, filters)
        
        # Offer explanation
        ask_for_explanation(results, recommender, interests)
        
        # Ask to continue
        if not ask_to_continue():
            break
    
    # Goodbye message
    print("\n" + "="*80)
    print("👋 Thank you for using the Event Recommendation System!".center(80))
    print("🎉 Happy event discovering!".center(80))
    print("="*80 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
        sys.exit(0)
