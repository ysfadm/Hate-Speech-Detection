#!/usr/bin/env python
"""Test script to verify SQLite threading fix"""

import threading
import sys
import os

# Add src directory to path
src_path = os.path.join(os.path.dirname(__file__), 'src')
if os.path.exists(src_path):
    sys.path.insert(0, src_path)

from src.database import DatabaseManager

def test_database():
    """Test database operations"""
    try:
        db = DatabaseManager('test_db.db')
        print('✓ Database initialized successfully')
        
        # Add test analysis
        id1 = db.add_analysis('Test text', 0, 0.95, 'test text', 'naive_bayes')
        print(f'✓ Added analysis with ID: {id1}')
        
        # Get all analyses
        analyses = db.get_all_analyses(limit=10)
        print(f'✓ Retrieved {len(analyses)} analyses')
        
        # Get statistics
        stats = db.get_overall_statistics()
        if stats:
            stats_dict = dict(stats)
            print(f'✓ Total analyzed: {stats_dict.get("total_analyzed")}')
        
        print('\n✅ DATABASE TEST PASSED - Threading issue is FIXED!')
        return True
    except Exception as e:
        print(f'❌ Test failed: {e}')
        import traceback
        traceback.print_exc()
        return False

def test_threading():
    """Test multi-threaded database access"""
    try:
        db = DatabaseManager('test_threading_db.db')
        results = []
        
        def db_operation(thread_id):
            try:
                analysis_id = db.add_analysis(f'Test from thread {thread_id}', 1, 0.8)
                results.append((thread_id, analysis_id, 'OK'))
            except Exception as e:
                results.append((thread_id, None, str(e)))
        
        threads = []
        for i in range(5):
            t = threading.Thread(target=db_operation, args=(i,))
            threads.append(t)
            t.start()
        
        for t in threads:
            t.join()
        
        success_count = sum(1 for _, _, status in results if status == 'OK')
        print(f'\n✓ Threading test: {success_count}/5 threads succeeded')
        
        if success_count == 5:
            print('✅ THREADING TEST PASSED - Multi-threaded access works!')
            return True
        else:
            print('❌ Some threads failed')
            return False
    except Exception as e:
        print(f'❌ Threading test failed: {e}')
        return False

if __name__ == '__main__':
    print('=== SQLite Threading Fix Verification ===\n')
    
    test1_passed = test_database()
    test2_passed = test_threading()
    
    if test1_passed and test2_passed:
        print('\n🎉 All tests passed! System is ready for use.')
        sys.exit(0)
    else:
        print('\n⚠️  Some tests failed. Check output above.')
        sys.exit(1)
